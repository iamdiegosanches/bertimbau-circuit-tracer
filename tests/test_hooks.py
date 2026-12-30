import copy

import pytest
import torch

from bertimbau_circuits.hooks import capture_mlp, get_layers, patch_mlp_out, recompose_layer

TOL = 1e-5


def n_hooks(model):
    return sum(len(m._forward_hooks) for m in model.modules())


def test_recomposicao_com_padding(tiny_model, padded_batch):
    ids, mask = padded_batch
    with torch.no_grad(), capture_mlp(tiny_model) as cache:
        out = tiny_model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
    assert cache.n_layers == 2
    for l in range(cache.n_layers):
        y = recompose_layer(tiny_model, l, cache.mlp_in[l], cache.mlp_out[l])
        # contra o hook da camada e contra a saída oficial do modelo
        assert (y - cache.layer_out[l]).abs().max() < TOL
        assert (y - out.hidden_states[l + 1]).abs().max() < TOL


def test_alvo_e_a_saida_da_mlp_e_nao_a_da_camada(tiny_model, padded_batch):
    ids, mask = padded_batch
    with torch.no_grad(), capture_mlp(tiny_model) as cache:
        tiny_model(input_ids=ids, attention_mask=mask)
    layer = get_layers(tiny_model)[0]
    m = layer.output.dense(layer.intermediate(cache.mlp_in[0]))
    assert (m - cache.mlp_out[0]).abs().max() < TOL
    assert (cache.mlp_out[0] - cache.layer_out[0]).abs().max() > 1e-2


def test_padding_nao_muda_as_posicoes_reais(tiny_model, padded_batch):
    ids, mask = padded_batch
    with torch.no_grad(), capture_mlp(tiny_model) as lote:
        tiny_model(input_ids=ids, attention_mask=mask)
    for i in range(ids.shape[0]):
        n = int(mask[i].sum())
        with torch.no_grad(), capture_mlp(tiny_model) as so:
            tiny_model(input_ids=ids[i : i + 1, :n])
        for l in range(lote.n_layers):
            assert (lote.mlp_in[l][i, :n] - so.mlp_in[l][0]).abs().max() < TOL
            assert (lote.mlp_out[l][i, :n] - so.mlp_out[l][0]).abs().max() < TOL


def test_hooks_saem_e_pesos_nao_mudam(tiny_model, padded_batch):
    ids, mask = padded_batch
    antes = copy.deepcopy(tiny_model.state_dict())
    with torch.no_grad(), capture_mlp(tiny_model):
        tiny_model(input_ids=ids, attention_mask=mask)
    with torch.no_grad(), patch_mlp_out(tiny_model, lambda l, h, m: m * 0):
        tiny_model(input_ids=ids, attention_mask=mask)
    assert n_hooks(tiny_model) == 0
    for k, v in tiny_model.state_dict().items():
        assert torch.equal(v, antes[k])


def test_patch_identidade_e_patch_zero(tiny_model, padded_batch):
    ids, mask = padded_batch
    with torch.no_grad():
        base = tiny_model(input_ids=ids, attention_mask=mask).logits
        with patch_mlp_out(tiny_model, lambda l, h, m: None):
            igual = tiny_model(input_ids=ids, attention_mask=mask).logits
        with patch_mlp_out(tiny_model, lambda l, h, m: torch.zeros_like(m)):
            with capture_mlp(tiny_model) as cache:
                zerado = tiny_model(input_ids=ids, attention_mask=mask).logits
    assert torch.equal(base, igual)
    assert (base - zerado).abs().max() > 1e-3
    # com m = 0, a saída da camada vira LN2(h)
    y = recompose_layer(tiny_model, 0, cache.mlp_in[0], torch.zeros_like(cache.mlp_in[0]))
    assert (y - cache.layer_out[0]).abs().max() < TOL


def test_recusa_modelo_em_modo_treino(tiny_model):
    tiny_model.train()
    with pytest.raises(RuntimeError, match="eval"):
        with capture_mlp(tiny_model):
            pass
