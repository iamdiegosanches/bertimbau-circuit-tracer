"""Treino do transcoder (CLT ou PLT) sobre as MLPs do BERTimbau.

Uso:
    python -m bertimbau_circuits.train --config configs/base.yaml
    python -m bertimbau_circuits.train --config configs/base.yaml --resume

Na pasta de saída ficam: ``run.json`` (config, seed e versões), ``metrics.jsonl``
(uma linha por registro) e ``ckpt/`` (só o checkpoint mais recente).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import time
from dataclasses import asdict, dataclass, field
from itertools import islice
from pathlib import Path
from typing import Callable, Iterator

import torch
import yaml
from torch import Tensor, nn

from .data import ActivationBuffer, Batch, chunk_batches, is_val_doc, mlp_activations, wiki_docs
from .transcoder import Transcoder, TranscoderConfig

BatchSource = Callable[[str, int], Iterator[Batch]]  # (split, época do stream) -> lotes de tokens


@dataclass
class TrainConfig:
    # transcoder
    model_name: str = "neuralmind/bert-base-portuguese-cased"
    layers: list[int] = field(default_factory=lambda: list(range(12)))
    d_features: int = 6144
    k: int = 32
    cross_layer: bool = True
    # dados
    dataset: str = "wikimedia/wikipedia"
    dataset_config: str = "20231101.pt"
    seq_len: int = 128
    mask_prob: float = 0.15
    max_chunks_per_doc: int = 4
    val_frac: float = 0.01
    n_val_docs: int = 200
    model_batch: int = 64
    buffer_tokens: int = 200_000
    buffer_dtype: str = "float16"
    norm_tokens: int = 20_000
    # treino
    total_tokens: int = 100_000_000
    batch_tokens: int = 4096
    lr: float = 2e-4
    warmup_steps: int = 500
    decay_frac: float = 0.2
    grad_clip: float = 1.0
    aux_k: int = 64
    aux_frac: float = 0.25
    aux_coef: float = 1 / 32
    outlier_clip: float = 4.0  # teto da norma do alvo na loss, em múltiplos da norma mediana
    dead_tokens: int = 2_000_000
    log_every: int = 50
    eval_every: int = 1000
    ckpt_every: int = 1000
    # execução
    out_dir: str = "runs/base"
    seed: int = 0
    device: str = "cuda"
    min_free_gb: float = 6.0
    smoke: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> "TrainConfig":
        data = yaml.safe_load(Path(path).read_text()) or {}
        data.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**data)

    @property
    def total_steps(self) -> int:
        return self.total_tokens // self.batch_tokens


# ---------------------------------------------------------------- perdas


def token_weights(y: Tensor, clip: float | None) -> Tensor:
    """Peso por token e camada, ``[N, L, 1]``: 1 para normas típicas e ``(teto/norma)²`` acima do teto.

    Com o alvo normalizado pela mediana, a norma típica é ``sqrt(d)``. Um token com
    norma acima de ``clip`` vezes isso (na prática, ``[CLS]`` e ``[SEP]``) passa a
    contar pelo erro RELATIVO, como se a sua norma fosse o teto. Sem isso, esses
    poucos tokens somam quase toda a loss.
    """
    if clip is None:
        return y.new_ones(())
    cap = clip * y.shape[-1] ** 0.5
    return (cap / y.norm(dim=-1, keepdim=True).clamp_min(cap)).pow(2)


def losses(
    tc: Transcoder, h: Tensor, m: Tensor, dead: Tensor | None, aux_k: int, clip: float | None = None, aux_frac: float = 1.0
):
    """MSE normalizado por camada (somado) + loss auxiliar das features mortas.

    Devolve ``(mse [L], aux escalar, vals, idx, fvu [L])``. ``fvu`` aqui é o do
    lote de treino, com os mesmos pesos da loss. As pré-ativações são calculadas
    uma camada por vez, para não guardar ``[N, L, F]`` inteiro na memória. A loss
    auxiliar usa só a fração ``aux_frac`` do lote.
    """
    x, y = tc.norm_in(h), tc.norm_out(m)
    w = token_weights(y, clip)
    use_aux = dead is not None and aux_k > 0 and bool(dead.any())
    n_aux = max(1, int(x.shape[0] * aux_frac)) if use_aux else 0
    k_aux = min(aux_k, tc.cfg.d_features)
    vals, idx, a_vals, a_idx = [], [], [], []
    for l in range(tc.cfg.n_layers):
        pre = x[:, l] @ tc.W_enc[l] + tc.b_enc[l]
        v, i = tc.topk(pre)
        vals.append(v), idx.append(i)
        if use_aux:
            av, ai = pre[:n_aux].masked_fill(~dead[l], -1e9).topk(k_aux, dim=-1)
            a_vals.append(torch.relu(av)), a_idx.append(ai)
        del pre
    vals, idx = torch.stack(vals, 1), torch.stack(idx, 1)
    rec = tc.decode(vals, idx)
    mse = (w * (rec - y).pow(2)).mean((0, 2))
    with torch.no_grad():
        fvu = mse / (w * (y - y.mean(0)).pow(2)).mean((0, 2)).clamp_min(1e-8)
    aux = mse.new_zeros(())
    if use_aux:
        resid = (y - rec).detach()[:n_aux]
        wa = w[:n_aux] if w.ndim else w
        a_rec = tc.decode(torch.stack(a_vals, 1), torch.stack(a_idx, 1), bias=False)
        denom = (wa * (resid - resid.mean(0)).pow(2)).mean((0, 2)).clamp_min(1e-8)
        aux = ((wa * (a_rec - resid).pow(2)).mean((0, 2)) / denom).mean().nan_to_num(0.0)
    return mse, aux, vals, idx, fvu


def fire_counts(vals: Tensor, idx: Tensor, n_features: int) -> Tensor:
    """Quantas vezes cada feature ativou no lote: ``[L, F]``."""
    L = vals.shape[1]
    flat_idx = idx.permute(1, 0, 2).reshape(L, -1)
    flat_on = (vals > 0).permute(1, 0, 2).reshape(L, -1).to(torch.float32)
    return torch.zeros(L, n_features, device=vals.device).scatter_add_(1, flat_idx, flat_on)


class _Moments:
    """Acumula o que o FVU precisa (erro quadrático e variância do alvo), por camada."""

    def __init__(self, L: int, d: int, device):
        f64 = dict(dtype=torch.float64, device=device)
        self.sse, self.s2, self.s1, self.n = torch.zeros(L, **f64), torch.zeros(L, **f64), torch.zeros(L, d, **f64), 0

    def add(self, rec: Tensor, m: Tensor) -> None:
        if m.shape[0] == 0:
            return
        self.sse += (rec - m).double().pow(2).sum((0, 2))
        self.s1 += m.double().sum(0)
        self.s2 += m.double().pow(2).sum((0, 2))
        self.n += m.shape[0]

    def fvu(self) -> Tensor:
        return self.sse / (self.s2 - self.s1.pow(2).sum(-1) / max(self.n, 1))


@torch.no_grad()
def evaluate(
    tc: Transcoder, model: nn.Module, val_batches: list[Batch], device, batch_tokens: int = 4096, special_ids: tuple[int, ...] = ()
) -> list[dict]:
    """FVU, L0 e % de features mortas (nunca ativaram na validação), por camada.

    ``fvu`` conta todos os tokens. ``fvu_sem_especiais`` deixa de fora os tokens de
    ``special_ids`` (``[CLS]`` e ``[SEP]``), cuja norma enorme domina a variância total.
    """
    L, nf, d = tc.cfg.n_layers, tc.cfg.d_features, tc.cfg.d_model
    every, plain = _Moments(L, d, device), _Moments(L, d, device)
    l0 = torch.zeros(L, dtype=torch.float64, device=device)
    fired = torch.zeros(L, nf, device=device)
    was_training = tc.training
    tc.eval()
    for ids, attn in val_batches:
        h_all, m_all, tok_all = mlp_activations(model, tc.cfg.layers, ids, attn, device, return_ids=True)
        for i in range(0, h_all.shape[0], batch_tokens):
            h, m, tok = h_all[i : i + batch_tokens].float(), m_all[i : i + batch_tokens].float(), tok_all[i : i + batch_tokens]
            out = tc(h)
            every.add(out.recon, m)
            normal = torch.ones_like(tok, dtype=torch.bool)
            for s in special_ids:
                normal &= tok != s
            plain.add(out.recon[normal], m[normal])
            l0 += (out.vals > 0).sum((0, 2)).double()
            fired += fire_counts(out.vals, out.idx, nf)
    tc.train(was_training)
    fvu_all, fvu_plain = every.fvu(), plain.fvu()
    return [
        {
            "camada": tc.cfg.layers[l],
            "fvu": float(fvu_all[l]),
            "fvu_sem_especiais": float(fvu_plain[l]),
            "l0": float(l0[l] / every.n),
            "mortas_pct": float((fired[l] == 0).float().mean() * 100),
        }
        for l in range(L)
    ] + [{"tokens_validacao": every.n, "tokens_validacao_sem_especiais": plain.n}]


# ---------------------------------------------------------------- checkpoint


def _dir_bytes(tc: Transcoder) -> int:
    return 3 * sum(p.numel() * p.element_size() for p in tc.parameters())  # pesos + 2 momentos do Adam


def save_checkpoint(out_dir: Path, tc: Transcoder, opt, state: dict, min_free_gb: float) -> bool:
    """Grava em pasta temporária e troca no fim. Mantém só o checkpoint mais recente."""
    free = shutil.disk_usage(out_dir).free
    need = _dir_bytes(tc)
    if free - need < min_free_gb * 1e9:
        print(
            f"[AVISO] checkpoint NÃO gravado: {free / 1e9:.1f} GB livres, o checkpoint precisa de "
            f"{need / 1e9:.1f} GB e a reserva mínima é de {min_free_gb} GB.",
            flush=True,
        )
        return False
    tmp, cur, old = out_dir / "ckpt.tmp", out_dir / "ckpt", out_dir / "ckpt.old"
    shutil.rmtree(tmp, ignore_errors=True)
    tc.save_pretrained(tmp)
    torch.save({"opt": opt.state_dict(), **state}, tmp / "train_state.pt")
    shutil.rmtree(old, ignore_errors=True)
    if cur.exists():
        cur.rename(old)
    tmp.rename(cur)
    shutil.rmtree(old, ignore_errors=True)
    return True


def find_checkpoint(out_dir: Path) -> Path:
    for name in ("ckpt", "ckpt.old"):
        if (out_dir / name / "train_state.pt").exists():
            return out_dir / name
    raise FileNotFoundError(f"Nenhum checkpoint em {out_dir}.")


# ---------------------------------------------------------------- dados


def wiki_batch_source(cfg: TrainConfig, tokenizer) -> BatchSource:
    def source(split: str, epoch: int) -> Iterator[Batch]:
        if split == "val":
            docs = (d for d in wiki_docs(cfg.dataset, cfg.dataset_config) if is_val_doc(d[0], cfg.val_frac))
            docs, seed = islice(docs, cfg.n_val_docs), cfg.seed + 10_000
        else:
            stream = wiki_docs(cfg.dataset, cfg.dataset_config, seed=cfg.seed + epoch)
            docs, seed = (d for d in stream if not is_val_doc(d[0], cfg.val_frac)), cfg.seed + epoch
        return chunk_batches(docs, tokenizer, cfg.seq_len, cfg.model_batch, cfg.mask_prob, cfg.max_chunks_per_doc, seed)

    return source


def load_bert(name: str, device):
    from transformers import AutoTokenizer, BertForMaskedLM

    try:
        tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        model = BertForMaskedLM.from_pretrained(name, local_files_only=True)
    except OSError:
        tok = AutoTokenizer.from_pretrained(name)
        model = BertForMaskedLM.from_pretrained(name)
    return model.eval().requires_grad_(False).to(device), tok


# ---------------------------------------------------------------- loop


def lr_factor(step: int, cfg: TrainConfig) -> float:
    total = max(cfg.total_steps, 1)
    warm = (step + 1) / max(cfg.warmup_steps, 1)
    decay = (total - step) / max(cfg.decay_frac * total, 1)
    return max(0.0, min(1.0, warm, decay))


def train(
    cfg: TrainConfig,
    resume: bool = False,
    max_steps: int | None = None,
    model: nn.Module | None = None,
    batch_source: BatchSource | None = None,
    special_ids: tuple[int, ...] = (),
) -> Path:
    """Treina até ``cfg.total_steps`` (ou para em ``max_steps`` e salva). Devolve a pasta de saída."""
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)

    if model is None:
        model, tokenizer = load_bert(cfg.model_name, device)
        batch_source = batch_source or wiki_batch_source(cfg, tokenizer)
        special_ids = (tokenizer.cls_token_id, tokenizer.sep_token_id)
    assert batch_source is not None
    model = model.eval().requires_grad_(False).to(device)

    tcfg = TranscoderConfig(
        layers=list(cfg.layers),
        d_model=model.config.hidden_size,
        d_features=cfg.d_features,
        k=cfg.k,
        cross_layer=cfg.cross_layer,
        model_name=cfg.model_name,
        smoke=cfg.smoke,
    )
    metrics_path = out_dir / "metrics.jsonl"
    tag = {"smoke": True} if cfg.smoke else {}

    def log(row: dict) -> None:
        with metrics_path.open("a") as f:
            f.write(json.dumps({**row, **tag}, ensure_ascii=False) + "\n")

    if resume:
        ckpt = find_checkpoint(out_dir)
        tc = Transcoder.from_pretrained(ckpt, device).train()
        assert asdict(tc.cfg) == asdict(tcfg), "A config do checkpoint não bate com a config pedida."
        st = torch.load(ckpt / "train_state.pt", map_location=device, weights_only=True)
        step, tokens, epoch = st["step"], st["tokens"], st["stream_epoch"] + 1
        since_fired = st["since_fired"].to(device)
    else:
        if metrics_path.exists() or (out_dir / "ckpt").exists():
            raise FileExistsError(f"{out_dir} já tem um treino. Use --resume ou outra pasta.")
        tc = Transcoder(tcfg).to(device).train()
        st, step, tokens, epoch = None, 0, 0, 0
        since_fired = torch.zeros(tcfg.n_layers, tcfg.d_features, device=device)
        (out_dir / "run.json").write_text(
            json.dumps(
                {
                    "config": asdict(cfg),
                    "tipo": tcfg.kind,
                    "n_decoders": tc.n_decoders(),
                    "n_parametros": tc.n_params(),
                    "torch": torch.__version__,
                    "inicio": time.strftime("%Y-%m-%d %H:%M:%S"),
                    **tag,
                },
                indent=2,
                ensure_ascii=False,
            )
        )

    opt = torch.optim.Adam(tc.parameters(), lr=cfg.lr, betas=(0.9, 0.999))
    if st is not None:
        opt.load_state_dict(st["opt"])
        del st

    val_batches = list(batch_source("val", 0))
    buffer = ActivationBuffer(
        model,
        batch_source("train", epoch),
        tcfg.layers,
        cfg.buffer_tokens,
        cfg.batch_tokens,
        device,
        dtype=getattr(torch, cfg.buffer_dtype),
        seed=cfg.seed + epoch,
    )
    if not resume:
        tc.set_norm(*buffer.sample(cfg.norm_tokens), clip=cfg.outlier_clip)
    else:
        log({"kind": "resume", "step": step, "tokens": tokens, "stream_epoch": epoch})

    stop = {"flag": False}

    def on_signal(_sig, _frm):
        stop["flag"] = True

    try:
        signal.signal(signal.SIGTERM, on_signal)
        signal.signal(signal.SIGINT, on_signal)
    except ValueError:  # fora da thread principal
        pass

    def state() -> dict:
        return {"step": step, "tokens": tokens, "stream_epoch": epoch, "since_fired": since_fired}

    def do_eval() -> None:
        rows = evaluate(tc, model, val_batches, device, cfg.batch_tokens, special_ids)
        log({"kind": "val", "step": step, "tokens": tokens, "por_camada": rows[:-1], **rows[-1]})
        fvu = " ".join(f"{r['fvu_sem_especiais']:.3f}" for r in rows[:-1])
        fvu_all = " ".join(f"{r['fvu']:.3f}" for r in rows[:-1])
        dead = " ".join(f"{r['mortas_pct']:.0f}" for r in rows[:-1])
        print(f"[val] passo {step} | FVU sem [CLS]/[SEP]: {fvu} | FVU todos os tokens: {fvu_all} | mortas %: {dead}", flush=True)

    total, last_step = cfg.total_steps, cfg.total_steps if max_steps is None else min(max_steps, cfg.total_steps)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0, tok0 = time.time(), tokens
    print(f"{tcfg.kind} | {tc.n_decoders()} decoders | {tc.n_params() / 1e6:.1f} M parâmetros | passo {step}/{total}", flush=True)

    for h, m in buffer:
        if step >= last_step or stop["flag"]:
            break
        for g in opt.param_groups:
            g["lr"] = cfg.lr * lr_factor(step, cfg)
        dead = since_fired > cfg.dead_tokens
        mse, aux, vals, idx, fvu = losses(tc, h, m, dead, cfg.aux_k, cfg.outlier_clip, cfg.aux_frac)
        loss = mse.sum() + cfg.aux_coef * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(tc.parameters(), cfg.grad_clip)
        opt.step()

        with torch.no_grad():
            since_fired += h.shape[0]
            since_fired[fire_counts(vals, idx, tcfg.d_features) > 0] = 0
        step += 1
        tokens += h.shape[0]

        if step % cfg.log_every == 0:
            row = {
                "kind": "train",
                "step": step,
                "tokens": tokens,
                "loss": mse.detach().sum().item(),
                "aux": float(aux.detach()),
                "fvu_medio": float(fvu.mean()),
                "mortas_pct_treino": float(dead.float().mean() * 100),
                "lr": opt.param_groups[0]["lr"],
                "tokens_por_s": (tokens - tok0) / (time.time() - t0),
            }
            if device.type == "cuda":
                row["vram_pico_gb"] = torch.cuda.max_memory_allocated() / 1e9
            log(row)
            print(
                f"passo {step}/{total} | loss {row['loss']:.4f} | FVU médio {row['fvu_medio']:.4f} | "
                f"{row['tokens_por_s']:.0f} tok/s" + (f" | VRAM pico {row['vram_pico_gb']:.1f} GB" if "vram_pico_gb" in row else ""),
                flush=True,
            )
        if step % cfg.eval_every == 0:
            do_eval()
        if step % cfg.ckpt_every == 0 and step < last_step:
            save_checkpoint(out_dir, tc, opt, state(), cfg.min_free_gb)

    if step % cfg.eval_every != 0:
        do_eval()
    saved = save_checkpoint(out_dir, tc, opt, state(), cfg.min_free_gb)
    done = step >= total
    log({"kind": "fim" if done else "pausa", "step": step, "tokens": tokens, "checkpoint_gravado": saved})
    print(f"{'Treino completo' if done else 'Pausado'} no passo {step}/{total}. Checkpoint gravado: {saved}.", flush=True)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-steps", type=int, default=None, help="para neste passo e salva (para testar a retomada)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    cfg = TrainConfig.from_yaml(args.config, out_dir=args.out_dir, device=args.device)
    train(cfg, resume=args.resume, max_steps=args.max_steps)
    # O streaming do `datasets` deixa threads abertas que podem travar o fim do processo.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
