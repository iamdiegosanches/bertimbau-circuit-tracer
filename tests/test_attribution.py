import pytest
import torch

from bertimbau_circuits.attribution import attribute_ids
from bertimbau_circuits.hooks import capture_mlp
from bertimbau_circuits.replacement import mlm_head, record, replace_mlps
from bertimbau_circuits.transcoder import Transcoder, TranscoderConfig

IDS = torch.tensor([2, 17, 45, 4, 63, 88, 9, 3])
MASK_POS = 3


def make_tc(cross_layer, layers=(0, 1)):
    torch.manual_seed(3)
    tc = Transcoder(TranscoderConfig(layers=list(layers), d_model=32, d_features=64, k=6, cross_layer=cross_layer))
    with torch.no_grad():
        for w in tc.W_dec:
            w.add_(0.3 * torch.randn_like(w))
        tc.b_dec.add_(0.1 * torch.randn_like(tc.b_dec))
        tc.b_enc.add_(0.1 * torch.randn_like(tc.b_enc))
        tc.in_scale.copy_(torch.rand(len(layers)) + 0.5)
        tc.out_scale.copy_(torch.rand(len(layers)) + 0.5)
    return tc.eval()


def test_forward_refeito_a_mao_reproduz_o_modelo(tiny_model):
    with torch.no_grad(), capture_mlp(tiny_model) as cache:
        ref = tiny_model(input_ids=IDS[None]).logits[0]
    rec = record(tiny_model, IDS)
    assert (mlm_head(tiny_model, rec.y) - ref).abs().max() < 1e-4
    for l in range(2):
        assert (rec.h[l] - cache.mlp_in[l][0]).abs().max() < 1e-5
        assert (rec.m[l] - cache.mlp_out[l][0]).abs().max() < 1e-5


@pytest.mark.parametrize("cross_layer", [True, False])
def test_substituicao_com_erros_reproduz_os_logits(tiny_model, padded_batch, cross_layer):
    ids, mask = padded_batch
    tc = make_tc(cross_layer)
    with torch.no_grad():
        with capture_mlp(tiny_model) as cache:
            ref = tiny_model(input_ids=ids, attention_mask=mask).logits
        h = torch.stack(cache.mlp_in, 2)  # [B, T, L, d]
        m = torch.stack(cache.mlp_out, 2)
        err = m - tc(h.flatten(0, 1)).recon.view_as(m)
        with replace_mlps(tiny_model, tc, errors=err):
            com = tiny_model(input_ids=ids, attention_mask=mask).logits
        with replace_mlps(tiny_model, tc):
            sem = tiny_model(input_ids=ids, attention_mask=mask).logits
    assert (com - ref).abs().max() < 1e-4
    assert (sem - ref).abs().max() > 1e-2  # sem os erros, o transcoder aleatório muda a saída


@pytest.mark.parametrize("cross_layer", [True, False])
@pytest.mark.parametrize("layers", [(0, 1), (0,), (1,)])
def test_soma_das_arestas_fecha(tiny_model, cross_layer, layers):
    g = attribute_ids(tiny_model, make_tc(cross_layer, layers), IDS, MASK_POS, dtype=torch.float64)
    assert g.n_feat > 20
    # todas as features e, por último, a projeção de saída
    assert g.completeness_error().max() < 1e-3
    assert g.completeness_error().max() < 1e-9  # é afim: fecha na precisão da máquina
    assert (g.target_values[:-1] - g.feat_act).abs().max() < 1e-9  # ativa => ativação == pré-ativação
    s = g.leaf_summary()
    assert s["erro_relativo_da_soma"] < 1e-3
    assert abs(s["influencia_tokens"] + s["influencia_erros"] + s["influencia_bias"] - 1) < 1e-9


def test_fecha_tambem_em_float32(tiny_model):
    g = attribute_ids(tiny_model, make_tc(True), IDS, MASK_POS)
    assert g.completeness_error().max() < 1e-3
    assert g.leaf_summary()["erro_relativo_da_soma"] < 1e-3


def test_arestas_respeitam_a_ordem_das_camadas(tiny_model):
    g = attribute_ids(tiny_model, make_tc(True), IDS, MASK_POS, dtype=torch.float64)
    feat = g.adj[: g.n_feat, g.sl_feat]
    later_or_same = g.feat_layer[None, :] >= g.feat_layer[:, None]  # fonte na mesma camada ou depois do alvo
    assert feat[later_or_same].abs().max() == 0
    assert feat[~later_or_same].abs().max() > 0
    # no PLT, a feature da camada 0 só escreve na camada 0
    p = attribute_ids(tiny_model, make_tc(False), IDS, MASK_POS, dtype=torch.float64)
    assert p.write_norms[p.feat_layer == 0][:, 1].abs().max() == 0
    assert g.write_norms[g.feat_layer == 0][:, 1].abs().min() > 0


def test_detalhe_por_camada_soma_a_aresta(tiny_model):
    g = attribute_ids(tiny_model, make_tc(True), IDS, MASK_POS, dtype=torch.float64, node_threshold=0.95)
    assert len(g.breakdown) > 0
    for (r, c), per in g.breakdown.items():
        assert abs(float(per.sum()) - float(g.adj[r, c])) < 1e-9


def test_padding_nao_altera_o_grafo(tiny_model):
    tc = make_tc(True)
    g = attribute_ids(tiny_model, tc, IDS, MASK_POS, dtype=torch.float64)
    ids = torch.cat([IDS, torch.zeros(5, dtype=torch.long)])
    attn = torch.cat([torch.ones(8), torch.zeros(5)]).long()
    gp = attribute_ids(tiny_model, tc, ids, MASK_POS, attention_mask=attn, dtype=torch.float64)
    assert gp.adj.shape == g.adj.shape
    assert torch.equal(gp.feat_idx, g.feat_idx)
    assert (gp.adj - g.adj).abs().max() < 1e-9


def test_exporta_grafo_podado(tiny_model):
    g = attribute_ids(tiny_model, make_tc(True), IDS, MASK_POS)
    d = g.to_dict()
    kinds = {n["tipo"] for n in d["nos"]}
    assert "token" in kinds and "feature" in kinds
    ids = {n["id"] for n in d["nos"]} | {"saida"}
    assert all(e["de"] in ids and e["para"] in ids for e in d["arestas"])
    assert any(e["para"] == "saida" for e in d["arestas"])
    assert 0 < d["resumo"]["features_no_grafo"] < d["resumo"]["features_ativas"]
    assert len(d["contrib_tokens"]) == len(IDS)


def test_html_e_gerado(tiny_model, tmp_path):
    g = attribute_ids(tiny_model, make_tc(True), IDS, MASK_POS)
    g.example_fn = lambda layer, feat: [{"tokens": ["a", "b", "c"], "centro": 1, "ativacao": 1.5}]
    out = tmp_path / "g.html"
    g.save_html(out)
    html = out.read_text(encoding="utf-8")
    assert "BertimbauCircuit.mount" in html and "<svg" not in html[:200]
    assert "http://" not in html.replace("http://www.w3.org/2000/svg", "") and "https://" not in html  # abre sem internet
    d = g.to_dict()
    feats = [n for n in d["nos"] if n["tipo"] == "feature"]
    assert all(len(n["escrita"]) == 2 and n["posicoes_ativas"] and n["exemplos"] for n in feats)
    assert sum(n for _l, _p, n in d["fantasmas"]) + len(feats) == d["resumo"]["features_ativas"]


def test_intervencao_com_valor_original_nao_altera_os_logits(tiny_model):
    from bertimbau_circuits.attribution import CircuitTracer
    from bertimbau_circuits.intervene import feature_activations

    class Tok:
        mask_token, mask_token_id, pad_token_id = "[MASK]", 4, 0

        def __call__(self, text, return_tensors=None):
            return {"input_ids": IDS[None]}

        def convert_ids_to_tokens(self, i):
            return [str(x) for x in i] if isinstance(i, list) else str(i)

    tracer = CircuitTracer(tiny_model, Tok(), make_tc(True))
    g = tracer.attribute("x [MASK] y")
    keys = [(int(g.feat_layer[j]), int(g.feat_pos[j]), int(g.feat_idx[j])) for j in range(0, g.n_feat, 7)]
    original = feature_activations(tracer, IDS, keys)
    assert all(abs(original[k] - float(g.feat_act[j])) < 1e-4 for k, j in zip(keys, range(0, g.n_feat, 7)))
    same = tracer.intervene("x [MASK] y", original)
    assert torch.equal(same.logits_before, same.logits_after)
    off = tracer.intervene("x [MASK] y", {k: 0.0 for k in keys})
    assert (off.logits_before - off.logits_after).abs().max() > 1e-4
    assert off.kl() > 0
