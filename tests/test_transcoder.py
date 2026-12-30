import json

import pytest
import torch

from bertimbau_circuits.train import TrainConfig, losses, train
from bertimbau_circuits.transcoder import Transcoder, TranscoderConfig


def make(cross_layer, L=3, d=16, F=40, k=4):
    torch.manual_seed(0)
    tc = Transcoder(TranscoderConfig(layers=list(range(L)), d_model=d, d_features=F, k=k, cross_layer=cross_layer))
    with torch.no_grad():  # tira os decoders cross-layer do zero para o teste valer
        for w in tc.W_dec:
            w.add_(0.1 * torch.randn_like(w))
        tc.in_scale.copy_(torch.tensor([1.5, 2.0, 0.5]))
        tc.out_scale.copy_(torch.tensor([3.0, 0.7, 1.2]))
    return tc


def test_numero_de_decoders():
    assert make(True).n_decoders() == 6
    assert make(False).n_decoders() == 3
    full = TranscoderConfig()
    n = sum(full.n_layers - s for s in range(full.n_layers))
    assert n == 78
    params = (n + 12) * full.d_features * full.d_model + 12 * (full.d_features + full.d_model)
    assert 420e6 < params < 430e6


@pytest.mark.parametrize("cross_layer", [True, False])
def test_decode_esparso_igual_ao_denso(cross_layer):
    tc = make(cross_layer)
    h = torch.randn(50, 3, 16)
    out = tc(h)
    dense = torch.zeros(50, 3, 40).scatter_(2, out.idx, out.vals)
    ref = tc.denorm_out(tc.decode_dense(dense))
    assert (out.recon - ref).abs().max() < 1e-5
    assert ((out.vals > 0).sum(-1) <= 4).all()


def test_plt_nao_escreve_em_outras_camadas():
    tc = make(False)
    with pytest.raises(IndexError):
        tc.decoder(0, 1)
    assert make(True).decoder(0, 2).shape == (40, 16)


@pytest.mark.parametrize("cross_layer", [True, False])
def test_20_passos_reduzem_a_loss(cross_layer):
    tc = make(cross_layer)
    torch.manual_seed(1)
    h, m = torch.randn(256, 3, 16), torch.randn(256, 3, 16)
    opt = torch.optim.Adam(tc.parameters(), lr=1e-2)
    hist = []
    for _ in range(20):
        mse, aux, *_ = losses(tc, h, m, None, 0)
        loss = mse.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(loss))
    assert hist[-1] < 0.9 * hist[0]


def test_loss_auxiliar_da_gradiente_para_features_mortas():
    tc = make(True)
    h, m = torch.randn(64, 3, 16), torch.randn(64, 3, 16)
    dead = torch.zeros(3, 40, dtype=torch.bool)
    dead[:, 30:] = True
    _, aux, *_ = losses(tc, h, m, dead, 8)
    aux.backward()
    assert torch.isfinite(aux) and aux > 0
    assert tc.W_dec[0].grad[30:].abs().sum() > 0
    assert tc.W_dec[0].grad[:30].abs().sum() == 0


@pytest.mark.parametrize("cross_layer", [True, False])
def test_salvar_e_carregar_da_a_mesma_saida(cross_layer, tmp_path):
    tc = make(cross_layer).eval()
    h = torch.randn(10, 3, 16)
    tc.save_pretrained(tmp_path)
    again = Transcoder.from_pretrained(tmp_path)
    assert again.cfg == tc.cfg
    assert torch.equal(tc(h).recon, again(h).recon)
    assert torch.equal(again.out_scale, tc.out_scale)


def random_source(split, epoch):
    g = torch.Generator().manual_seed(100 if split == "val" else epoch)
    for _ in range(4 if split == "val" else 400):
        ids = torch.randint(5, 100, (8, 20), generator=g)
        attn = torch.ones_like(ids)
        attn[::2, 14:] = 0
        yield ids, attn


@pytest.mark.parametrize("cross_layer", [True, False])
def test_treino_salva_retoma_e_registra_metricas(tiny_model, tmp_path, cross_layer):
    cfg = TrainConfig(
        layers=[0, 1], d_features=48, k=4, cross_layer=cross_layer, buffer_tokens=1024, buffer_dtype="float32",
        norm_tokens=256, total_tokens=30 * 128, batch_tokens=128, lr=1e-3, warmup_steps=2, log_every=5,
        eval_every=10, ckpt_every=10, out_dir=str(tmp_path / "run"), device="cpu", min_free_gb=0.0, smoke=True,
    )
    antes = {k: v.clone() for k, v in tiny_model.state_dict().items()}
    out = train(cfg, max_steps=15, model=tiny_model, batch_source=random_source, special_ids=(5, 6))
    st = torch.load(out / "ckpt" / "train_state.pt", weights_only=True)
    assert st["step"] == 15
    w15 = Transcoder.from_pretrained(out / "ckpt").W_enc.clone()

    with pytest.raises(FileExistsError):
        train(cfg, model=tiny_model, batch_source=random_source)

    train(cfg, resume=True, model=tiny_model, batch_source=random_source)
    st = torch.load(out / "ckpt" / "train_state.pt", weights_only=True)
    assert st["step"] == 30 and st["tokens"] == 30 * 128
    assert not torch.equal(w15, Transcoder.from_pretrained(out / "ckpt").W_enc)
    assert not (out / "ckpt.tmp").exists() and not (out / "ckpt.old").exists()

    rows = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]
    assert all(r["smoke"] for r in rows)
    kinds = [r["kind"] for r in rows]
    assert "resume" in kinds and kinds[-1] == "fim" and "pausa" in kinds
    vals = [r for r in rows if r["kind"] == "val"]
    assert [v["step"] for v in vals] == [10, 15, 20, 30]
    for v in vals:
        assert [c["camada"] for c in v["por_camada"]] == [0, 1]
        for c in v["por_camada"]:
            assert 0 <= c["fvu"] < 5 and 0 <= c["fvu_sem_especiais"] < 5 and 0 < c["l0"] <= 4 and 0 <= c["mortas_pct"] <= 100
    assert vals[-1]["por_camada"][0]["fvu"] < vals[0]["por_camada"][0]["fvu"]
    # o BERT não muda
    for k, v in tiny_model.state_dict().items():
        assert torch.equal(v, antes[k])
    assert not tiny_model.training


def test_checkpoint_nao_grava_sem_espaco(tiny_model, tmp_path, capsys):
    cfg = TrainConfig(
        layers=[0, 1], d_features=48, k=4, buffer_tokens=512, buffer_dtype="float32", norm_tokens=128,
        total_tokens=3 * 128, batch_tokens=128, out_dir=str(tmp_path / "run"), device="cpu", min_free_gb=1e9,
    )
    out = train(cfg, model=tiny_model, batch_source=random_source)
    assert not (out / "ckpt").exists()
    assert "NÃO gravado" in capsys.readouterr().out


def test_teto_de_norma_na_loss():
    from bertimbau_circuits.train import token_weights

    y = torch.randn(10, 2, 16)
    y = y / y.norm(dim=-1, keepdim=True) * 4.0  # norma tipica = sqrt(16)
    y[0] *= 100
    w = token_weights(y, 4.0)
    assert torch.allclose(w[1:], torch.ones_like(w[1:]))
    assert torch.allclose((w[0] * y[0].pow(2)).sum(-1), torch.full((2,), 16.0 * 16.0))  # conta como norma = teto
    assert token_weights(y, None).ndim == 0
