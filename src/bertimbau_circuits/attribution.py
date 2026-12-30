"""Grafo de atribuição da previsão de um ``[MASK]``.

Aresta = valor da fonte × gradiente da pré-ativação do alvo em relação à fonte,
no modelo de substituição local (atenção e LayerNorms congelados, MLPs trocadas
por features + erro). Nesse modelo todo alvo é função afim das fontes, então a
soma das arestas mais os biases é igual ao valor do alvo.

A saída é a projeção do último estado oculto no ``[MASK]`` sobre o gradiente do
logit centrado do alvo. A cabeça MLM não é linear; essa direção é uma
aproximação local, e o valor da projeção não é o logit.
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch
from torch import Tensor, nn

from .graph import VIZ_MAX_EDGES, VIZ_MAX_NODES, Graph
from .replacement import frozen_forward, mlm_head, output_direction, record
from .transcoder import Transcoder


def _batched_grads(out: Tensor, E: Tensor, M: Tensor, G: Tensor) -> tuple[Tensor, Tensor]:
    gE, gM = torch.autograd.grad(out, [E, M], grad_outputs=G, is_grads_batched=True, retain_graph=True, allow_unused=True)
    B = G.shape[0]
    if gE is None:
        gE = E.new_zeros(B, *E.shape)
    if gM is None:
        gM = M.new_zeros(B, *M.shape)
    return gE, gM


def attribute_ids(
    model: nn.Module,
    tc: Transcoder,
    ids: Tensor,
    mask_pos: int,
    target_id: int | None = None,
    *,
    attention_mask: Tensor | None = None,
    dtype: torch.dtype = torch.float32,
    batch_size: int = 256,
    node_threshold: float = 0.8,
    edge_threshold: float = 0.98,
    max_nodes: int | None = VIZ_MAX_NODES,
    max_edges: int | None = VIZ_MAX_EDGES,
    tokens: list[str] | None = None,
    id_to_token=str,
    text: str = "",
    top_k: int = 10,
    smoke: bool = False,
) -> Graph:
    """Monta o grafo para uma sequência de ids (1-D). Posições de ``[PAD]`` são descartadas."""
    if attention_mask is not None:
        keep = attention_mask.bool()
        if not bool(keep[mask_pos]):
            raise ValueError("A posição do [MASK] está em uma posição de padding.")
        mask_pos = int(keep[:mask_pos].sum())
        ids = ids[keep]
    device = next(model.parameters()).device
    ids = ids.to(device)
    T = ids.shape[0]
    L = model.config.num_hidden_layers
    tc_layers = list(tc.cfg.layers)
    tcd = tc if tc.W_enc.dtype == dtype else copy.deepcopy(tc).to(dtype)
    tcd = tcd.to(device).eval()

    # 1. forward original e previsões
    rec = record(model, ids, dtype)
    with torch.no_grad():
        logits = mlm_head(model, rec.y[mask_pos])
        probs = logits.softmax(-1)
    if target_id is None:
        target_id = int(logits.argmax())
    top = probs.topk(min(top_k, probs.shape[0]))
    predictions = [(id_to_token(int(i)), float(p)) for p, i in zip(top.values, top.indices)]

    # 2. features ativas e erros
    with torch.no_grad():
        out = tcd(rec.h[tc_layers].transpose(0, 1))  # [T, Ltc, ...]
        m_hat = torch.zeros_like(rec.m)
        m_hat[tc_layers] = out.recon.transpose(0, 1)
        err = rec.m - m_hat
        nz = (out.vals > 0).permute(1, 0, 2).nonzero()  # (li, pos, k), ordenado por camada e posição
        f_li, f_pos = nz[:, 0], nz[:, 1]
        f_idx = out.idx[f_pos, f_li, nz[:, 2]]
        f_act = out.vals[f_pos, f_li, nz[:, 2]]
        f_pre = out.pre[f_pos, f_li, f_idx]
        n_feat = int(nz.shape[0])
        layer_of = torch.tensor(tc_layers, device=device)
        bdec = torch.zeros(L, tcd.cfg.d_model, dtype=dtype, device=device)
        bdec[tc_layers] = tcd.b_dec * tcd.out_scale[:, None]
        # vetor que cada feature escreve em cada camada: D[(si, lj)] = ativação × decoder
        groups = [(f_li == li).nonzero().flatten() for li in range(len(tc_layers))]
        D: dict[tuple[int, int], Tensor] = {}
        write_norms = torch.zeros(n_feat, L, dtype=dtype, device=device)
        for si, nodes in enumerate(groups):
            if len(nodes) == 0:
                continue
            for lj in range(si, si + tcd.n_targets(si)):
                vec = tcd.W_dec[si][f_idx[nodes], lj - si, :] * tcd.out_scale[lj] * f_act[nodes, None]
                D[(si, lj)] = vec
                write_norms[nodes, tc_layers[lj]] = vec.norm(dim=-1)
        # parte dos biases: forward congelado com todas as fontes zeradas
        h0, y0 = frozen_forward(model, rec, torch.zeros_like(rec.tok), torch.zeros_like(rec.m))
    u = output_direction(model, rec.y[mask_pos], target_id)

    # 3. forward congelado, com as fontes como folhas do autograd
    E = rec.tok.clone().requires_grad_(True)
    M = rec.m.clone().requires_grad_(True)
    with torch.enable_grad():
        hs, y = frozen_forward(model, rec, E, M)
    if float((y.detach() - rec.y).abs().max()) > 1e-3 * float(rec.y.abs().max()):
        raise RuntimeError("O forward congelado não reproduziu o forward original.")

    def feature_edges(gM: Tensor, t: int, per_layer: bool = False) -> Tensor:
        """Arestas feature -> alvo na camada ``t``: soma do que a feature escreveu nas MLPs antes de ``t``."""
        B = gM.shape[0]
        res = gM.new_zeros((B, n_feat, L) if per_layer else (B, n_feat))
        for (si, lj), vec in D.items():
            lw = tc_layers[lj]
            if lw >= t:
                continue
            nodes = groups[si]
            e = torch.einsum("bnd,nd->bn", gM[:, lw, f_pos[nodes]], vec)
            if per_layer:
                res[:, nodes, lw] = e
            else:
                res[:, nodes] += e
        return res

    def backward(rows: Tensor) -> tuple[Tensor, Tensor, int, Tensor]:
        """Gradientes de um lote de alvos da mesma camada: ``(gE, gM, camada, parte fixa do bias)``."""
        if int(rows[0]) == n_feat:  # nó de saída
            G = torch.zeros(1, T, tcd.cfg.d_model, dtype=dtype, device=device)
            G[0, mask_pos] = u
            gE, gM = _batched_grads(y, E, M, G)
            return gE, gM, L, (u * y0[mask_pos]).sum().reshape(1)
        li = int(f_li[rows[0]])
        t = tc_layers[li]
        w = tcd.W_enc[li][:, f_idx[rows]].T / tcd.in_scale[li]  # [B, d]
        G = torch.zeros(len(rows), T, tcd.cfg.d_model, dtype=dtype, device=device)
        G[torch.arange(len(rows)), f_pos[rows]] = w
        gE, gM = _batched_grads(hs[t], E, M, G)
        fixed = (w * h0[t][f_pos[rows]]).sum(-1) + tcd.b_enc[li][f_idx[rows]]
        return gE, gM, t, fixed

    batches = [g[i : i + batch_size] for g in groups for i in range(0, len(g), batch_size)]
    batches.append(torch.tensor([n_feat], device=device))
    adj = torch.zeros(n_feat + 1, T + n_feat + L * T + 1, dtype=dtype, device=device)
    for rows in batches:
        gE, gM, t, fixed = backward(rows)
        with torch.no_grad():
            adj[rows, :T] = torch.einsum("btd,td->bt", gE, rec.tok)
            adj[rows, T : T + n_feat] = feature_edges(gM, t)
            adj[rows, T + n_feat : -1] = torch.einsum("bltd,ltd->blt", gM, err).flatten(1)
            adj[rows, -1] = fixed + torch.einsum("bltd,ld->b", gM, bdec)

    target_values = torch.cat([f_pre, (u * rec.y[mask_pos]).sum().reshape(1)])
    graph = Graph(
        text=text,
        tokens=tokens or [id_to_token(int(i)) for i in ids],
        mask_pos=mask_pos,
        target=id_to_token(target_id),
        target_id=target_id,
        target_prob=float(probs[target_id]),
        target_logit=float(logits[target_id]),
        predictions=predictions,
        n_layers=L,
        tc_layers=tc_layers,
        tc_kind=tc.cfg.kind,
        feat_layer=layer_of[f_li].cpu(),
        feat_pos=f_pos.cpu(),
        feat_idx=f_idx.cpu(),
        feat_act=f_act.detach().cpu(),
        write_norms=write_norms.cpu(),
        adj=adj.cpu(),
        target_values=target_values.detach().cpu(),
        err_norm_frac=(err.norm(dim=-1) / rec.m.norm(dim=-1).clamp_min(1e-9)).cpu(),
        smoke=smoke,
    )

    # 4. para as arestas que sobrevivem à poda, guarda a contribuição por camada de escrita
    kept = [(r, c) for r, c, _w in graph.prune(node_threshold, edge_threshold, max_nodes, max_edges)["edges"] if T <= c < T + n_feat]
    by_row: dict[int, list[int]] = {}
    for r, c in kept:
        by_row.setdefault(r, []).append(c)
    same_layer: dict[int, list[int]] = {}
    for r in by_row:
        same_layer.setdefault(L if r == n_feat else int(graph.feat_layer[r]), []).append(r)
    for _t, rs in same_layer.items():
        for i in range(0, len(rs), 64):
            rows = torch.tensor(rs[i : i + 64], device=device)
            _gE, gM, t, _fixed = backward(rows)
            with torch.no_grad():
                per = feature_edges(gM, t, per_layer=True).cpu()
            for b, r in enumerate(rows.tolist()):
                for c in by_row[r]:
                    graph.breakdown[(r, c)] = per[b, c - T]
    return graph


class CircuitTracer:
    """Junta o BERTimbau (nunca alterado, sempre em ``eval()``) e um transcoder treinado."""

    def __init__(self, model: nn.Module, tokenizer, transcoder: Transcoder, smoke: bool = False):
        self.model = model.eval().requires_grad_(False)
        self.tokenizer = tokenizer
        self.tc = transcoder.eval().requires_grad_(False)
        self.smoke = smoke or getattr(transcoder.cfg, "smoke", False)
        self.device = next(model.parameters()).device
        self.examples = None  # índice de exemplos por feature (FeatureExamples), se existir

    @classmethod
    def from_pretrained(cls, path: str | Path, device: str = "cpu") -> "CircuitTracer":
        """``path``: pasta local com ``config.json`` e ``transcoder.safetensors``, ou repo do Hugging Face."""
        from .train import load_bert

        tc = Transcoder.from_pretrained(path, device)
        model, tok = load_bert(tc.cfg.model_name, device)
        tracer = cls(model, tok, tc)
        from .examples import FILE, FeatureExamples

        folder = Path(path)
        if not folder.exists():  # repo do Hugging Face: os exemplos são opcionais
            try:
                from huggingface_hub import hf_hub_download

                folder = Path(hf_hub_download(str(path), FILE)).parent
            except Exception:
                folder = None
        if folder is not None:
            tracer.examples = FeatureExamples.load(folder, tc.cfg.layers)
        return tracer

    # ---- texto -----------------------------------------------------------
    def encode(self, text: str) -> tuple[Tensor, int]:
        mask = self.tokenizer.mask_token
        n = text.count(mask)
        if n == 0:
            raise ValueError(f'O texto precisa ter um {mask}. Exemplo: "A capital da França é {mask}."')
        if n > 1:
            raise ValueError(f"O texto tem {n} {mask}; este método explica uma previsão por vez. Deixe só um.")
        ids = self.tokenizer(text, return_tensors="pt")["input_ids"][0]
        if ids.shape[0] > 128:
            raise ValueError(f"O texto tem {ids.shape[0]} tokens; o limite é 128.")
        return ids, int((ids == self.tokenizer.mask_token_id).nonzero()[0])

    def target_id(self, target: str | None) -> int | None:
        if target is None:
            return None
        pieces = self.tokenizer.tokenize(target)
        if len(pieces) != 1:
            raise ValueError(
                f'O alvo "{target}" vira {len(pieces)} subtokens no BERTimbau: {pieces}. '
                "A atribuição explica um subtoken só; escolha um alvo que seja um único token."
            )
        return self.tokenizer.convert_tokens_to_ids(pieces[0])

    @torch.no_grad()
    def predict(self, text: str, top_k: int = 10) -> list[tuple[str, float]]:
        ids, pos = self.encode(text)
        probs = self.model(input_ids=ids[None].to(self.device)).logits[0, pos].softmax(-1)
        top = probs.topk(top_k)
        return [(self.tokenizer.convert_ids_to_tokens(int(i)), float(p)) for p, i in zip(top.values, top.indices)]

    def attribute(self, text: str, target: str | None = None, **kw) -> Graph:
        ids, pos = self.encode(text)
        graph = attribute_ids(
            self.model,
            self.tc,
            ids,
            pos,
            self.target_id(target),
            tokens=self.tokenizer.convert_ids_to_tokens(ids.tolist()),
            id_to_token=self.tokenizer.convert_ids_to_tokens,
            text=text,
            smoke=self.smoke,
            **kw,
        )
        if self.examples is not None:
            graph.example_fn = lambda layer, feat: self.examples.lookup(self.tokenizer, layer, feat)
        return graph

    def intervene(self, text: str, changes: dict, top_k: int = 10):
        from .intervene import intervene

        return intervene(self, text, changes, top_k=top_k)
