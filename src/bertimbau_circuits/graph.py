"""Grafo de atribuição: nós, arestas, influência e poda.

Ordem das FONTES (colunas de ``adj``):
    tokens ``[T]`` | features ``[n_feat]`` | erros ``[L*T]`` (camada, posição) | bias ``[1]``
Ordem dos ALVOS (linhas de ``adj``):
    features ``[n_feat]`` | saída ``[1]``

``adj[alvo, fonte]`` é a parte do valor do alvo (pré-ativação da feature, ou a
projeção de saída) que vem daquela fonte, no modelo de substituição local. A
soma de cada linha é igual ao valor do alvo.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor


# Tetos da versão desenhada: sem eles, um grafo do CLT de 12 camadas passa de cem mil arestas.
VIZ_MAX_NODES = 70
VIZ_MAX_EDGES = 300


@dataclass
class Graph:
    text: str
    tokens: list[str]
    mask_pos: int
    target: str
    target_id: int
    target_prob: float
    target_logit: float
    predictions: list[tuple[str, float]]  # top previsões do modelo original no [MASK]
    n_layers: int  # camadas do modelo
    tc_layers: list[int]  # camadas cobertas pelo transcoder
    tc_kind: str
    feat_layer: Tensor  # [n_feat] camada (do modelo) em que a feature lê
    feat_pos: Tensor
    feat_idx: Tensor
    feat_act: Tensor
    write_norms: Tensor  # [n_feat, L] ativação × norma do decoder, por camada de escrita
    adj: Tensor  # [n_feat + 1, T + n_feat + L*T + 1]
    target_values: Tensor  # [n_feat + 1] pré-ativações e, por último, a projeção de saída
    err_norm_frac: Tensor  # [L, T] |erro| / |m|, para referência
    smoke: bool = False
    breakdown: dict = field(default_factory=dict)  # (alvo, fonte feature) -> [L] por camada de escrita
    example_fn: object = None  # (camada, feature) -> exemplos de maior ativação, se houver índice
    meta: dict = field(default_factory=dict)

    # ---- índices ---------------------------------------------------------
    @property
    def T(self) -> int:
        return len(self.tokens)

    @property
    def n_feat(self) -> int:
        return int(self.feat_layer.shape[0])

    @property
    def out_row(self) -> int:
        return self.n_feat

    @property
    def sl_tok(self) -> slice:
        return slice(0, self.T)

    @property
    def sl_feat(self) -> slice:
        return slice(self.T, self.T + self.n_feat)

    @property
    def sl_err(self) -> slice:
        return slice(self.T + self.n_feat, self.T + self.n_feat + self.n_layers * self.T)

    @property
    def col_bias(self) -> int:
        return self.adj.shape[1] - 1

    @property
    def output_value(self) -> float:
        return float(self.target_values[-1])

    # ---- conferências ----------------------------------------------------
    def completeness_error(self) -> Tensor:
        """Erro relativo, por alvo, entre a soma das arestas (+ bias) e o valor do alvo."""
        total = self.adj.sum(1)
        return (total - self.target_values).abs() / self.target_values.abs().clamp_min(1e-6)

    # ---- influência ------------------------------------------------------
    def _propagate(self, weights: Tensor) -> Tensor:
        """Soma, sobre todos os caminhos até a saída, do produto dos pesos: ``[n_fontes]``."""
        v = weights[self.out_row].clone()
        total = v.clone()
        feats = weights[: self.n_feat]
        for _ in range(self.n_layers + 1):
            through = v[self.sl_feat]
            if not bool(through.abs().sum() > 0):
                break
            v = through @ feats
            total += v
        return total

    def influence(self) -> Tensor:
        """Influência sem sinal de cada fonte sobre a saída (linhas normalizadas em módulo).

        Nas folhas (tokens, erros e bias) a soma dá 1.
        """
        a = self.adj.abs()
        return self._propagate(a / a.sum(1, keepdim=True).clamp_min(1e-30))

    def contributions(self) -> Tensor:
        """Contribuição COM sinal de cada fonte para a projeção de saída.

        Como a ativação de uma feature ativa é igual à sua pré-ativação, cada
        aresta de entrada responde por ``aresta / pré-ativação`` do que a feature
        escreve. Nas folhas, a soma é igual à projeção de saída.
        """
        w = self.adj.clone()
        w[: self.n_feat] = w[: self.n_feat] / self.target_values[: self.n_feat, None]
        return self._propagate(w)

    def leaf_summary(self) -> dict:
        infl, contrib = self.influence(), self.contributions()
        tok, err, bias = contrib[self.sl_tok].sum(), contrib[self.sl_err].sum(), contrib[self.col_bias]
        total = float(tok + err + bias)
        return {
            "projecao_saida": self.output_value,
            "soma_tokens": float(tok),
            "soma_erros": float(err),
            "soma_bias": float(bias),
            "erro_relativo_da_soma": abs(total - self.output_value) / max(abs(self.output_value), 1e-6),
            "influencia_tokens": float(infl[self.sl_tok].sum()),
            "influencia_erros": float(infl[self.sl_err].sum()),
            "influencia_bias": float(infl[self.col_bias]),
        }

    def token_contributions(self) -> Tensor:
        return self.contributions()[self.sl_tok]

    # ---- poda ------------------------------------------------------------
    def prune(
        self, node_threshold: float = 0.8, edge_threshold: float = 0.98, max_nodes: int | None = None, max_edges: int | None = None
    ) -> dict:
        """Mantém as features e os erros que somam ``node_threshold`` da influência e,
        entre eles, as arestas que somam ``edge_threshold``. Tokens, bias e saída ficam sempre.
        ``max_nodes`` e ``max_edges`` são tetos opcionais (valem o que for mais restritivo).

        Devolve ``{"sources": fontes mantidas, "edges": [(alvo, fonte, peso)], "cobertura_nos",
        "cobertura_arestas"}``; as coberturas dizem que fração da influência ficou.
        """
        infl = self.influence()
        cand = torch.cat([torch.arange(self.sl_feat.start, self.sl_feat.stop), torch.arange(self.sl_err.start, self.sl_err.stop)])
        cand = cand.to(infl.device)
        order = infl[cand].argsort(descending=True)
        csum = infl[cand][order].cumsum(0)
        n_keep = int((csum < node_threshold * csum[-1]).sum()) + 1 if len(cand) else 0
        if max_nodes is not None:
            n_keep = min(n_keep, max_nodes)
        node_cover = float(csum[n_keep - 1] / csum[-1]) if n_keep else 0.0
        keep = torch.zeros(self.adj.shape[1], dtype=torch.bool, device=infl.device)
        keep[cand[order[:n_keep]]] = True
        keep[self.sl_tok] = True
        keep[self.col_bias] = True

        a = self.adj.abs()
        norm = a / a.sum(1, keepdim=True).clamp_min(1e-30)
        tgt_infl = torch.cat([infl[self.sl_feat], infl.new_ones(1)])
        tgt_keep = torch.cat([keep[self.sl_feat], keep.new_ones(1)])
        for _ in range(3):  # tira features que ficaram sem saída depois da poda de arestas
            score = norm * tgt_infl[:, None]
            score[~tgt_keep] = 0
            score[:, ~keep] = 0
            flat = score.flatten()
            order_e = flat.argsort(descending=True)
            csum_e = flat[order_e].cumsum(0)
            n_e = int((csum_e < edge_threshold * csum_e[-1]).sum()) + 1
            if max_edges is not None:
                n_e = min(n_e, max_edges)
            edge_cover = float(csum_e[n_e - 1] / csum_e[-1])
            kept_e = order_e[:n_e]
            kept_e = kept_e[flat[kept_e] > 0]
            rows, cols = kept_e // score.shape[1], kept_e % score.shape[1]
            has_out = torch.zeros_like(keep)
            has_out[cols] = True
            orphan = keep.clone()
            orphan[self.sl_tok] = False
            orphan[self.sl_err] = False
            orphan[self.col_bias] = False
            orphan &= ~has_out
            if not bool(orphan.any()):
                break
            keep &= ~orphan
            tgt_keep = torch.cat([keep[self.sl_feat], keep.new_ones(1)])
        edges = [(int(r), int(c), float(self.adj[r, c])) for r, c in zip(rows.tolist(), cols.tolist())]
        return {"sources": keep.nonzero().flatten().tolist(), "edges": edges, "cobertura_nos": node_cover, "cobertura_arestas": edge_cover}

    # ---- nomes -----------------------------------------------------------
    def words(self) -> list[dict]:
        """Agrupa subtokens (``##``) em palavras: ``[{"texto", "posicoes"}]``."""
        out: list[dict] = []
        for p, t in enumerate(self.tokens):
            if t.startswith("##") and out and not out[-1]["especial"]:
                out[-1]["texto"] += t[2:]
                out[-1]["posicoes"].append(p)
            else:
                out.append({"texto": t, "posicoes": [p], "especial": t in ("[CLS]", "[SEP]", "[PAD]")})
        return out

    def source_info(self, c: int) -> dict:
        T, nf = self.T, self.n_feat
        if c < T:
            return {"tipo": "token", "pos": c, "token": self.tokens[c]}
        if c < T + nf:
            j = c - T
            return {
                "tipo": "feature",
                "j": j,
                "camada": int(self.feat_layer[j]),
                "pos": int(self.feat_pos[j]),
                "feature": int(self.feat_idx[j]),
                "ativacao": float(self.feat_act[j]),
            }
        if c < self.col_bias:
            e = c - T - nf
            return {"tipo": "erro", "camada": e // T, "pos": e % T}
        return {"tipo": "bias"}

    # ---- exportação ------------------------------------------------------
    def to_dict(
        self, node_threshold: float = 0.8, edge_threshold: float = 0.98, max_nodes: int | None = VIZ_MAX_NODES, max_edges: int | None = VIZ_MAX_EDGES
    ) -> dict:
        """Versão podada, em tipos simples, para o HTML e para o site."""
        pruned = self.prune(node_threshold, edge_threshold, max_nodes, max_edges)
        infl, contrib = self.influence(), self.contributions()
        T, nf = self.T, self.n_feat

        def node_id(c: int) -> str:
            i = self.source_info(c)
            return {
                "token": lambda: f"t{i['pos']}",
                "feature": lambda: f"f{i['camada']}_{i['pos']}_{i['feature']}",
                "erro": lambda: f"e{i['camada']}_{i['pos']}",
                "bias": lambda: "bias",
            }[i["tipo"]]()

        used = {c for _r, c, _w in pruned["edges"]} | {T + r for r, _c, _w in pruned["edges"] if r < nf}
        used |= set(range(T))
        nodes, kept_feats = [], set()
        for c in sorted(used):
            i = self.source_info(c)
            if i["tipo"] == "bias":
                continue
            n = {"id": node_id(c), **i, "influencia": float(infl[c]), "contribuicao": float(contrib[c])}
            if i["tipo"] == "feature":
                j = n.pop("j")
                n["escrita"] = [round(float(x), 4) for x in self.write_norms[j]]
                same = (self.feat_layer == self.feat_layer[j]) & (self.feat_idx == self.feat_idx[j])
                n["posicoes_ativas"] = [[int(p), round(float(a), 3)] for p, a in zip(self.feat_pos[same], self.feat_act[same])]
                if self.example_fn is not None:
                    n["exemplos"] = self.example_fn(i["camada"], i["feature"])
                kept_feats.add(j)
            nodes.append(n)
        edges = []
        for r, c, w in pruned["edges"]:
            if c == self.col_bias:
                continue
            e = {"de": node_id(c), "para": "saida" if r == nf else node_id(T + r), "peso": w}
            if (r, c) in self.breakdown:
                e["por_camada"] = [round(float(x), 5) for x in self.breakdown[(r, c)]]
            edges.append(e)
        ghosts: dict[tuple[int, int], int] = {}
        for j in range(nf):
            if j not in kept_feats:
                key = (int(self.feat_layer[j]), int(self.feat_pos[j]))
                ghosts[key] = ghosts.get(key, 0) + 1
        return {
            "texto": self.text,
            "tokens": self.tokens,
            "palavras": self.words(),
            "mask_pos": self.mask_pos,
            "alvo": self.target,
            "prob_alvo": self.target_prob,
            "previsoes": [{"token": t, "prob": p} for t, p in self.predictions],
            "n_camadas": self.n_layers,
            "camadas_transcoder": self.tc_layers,
            "tipo_transcoder": self.tc_kind,
            "nos": nodes,
            "arestas": edges,
            "fantasmas": [[l, p, n] for (l, p), n in sorted(ghosts.items())],
            "contrib_tokens": [float(x) for x in contrib[self.sl_tok]],
            "resumo": {
                **self.leaf_summary(),
                "features_ativas": nf,
                "features_no_grafo": sum(n["tipo"] == "feature" for n in nodes),
                "erro_max_fechamento": float(self.completeness_error().max()),
                "limiar_nos": node_threshold,
                "limiar_arestas": edge_threshold,
                "teto_nos": max_nodes,
                "teto_arestas": max_edges,
                "cobertura_nos": pruned["cobertura_nos"],
                "cobertura_arestas": pruned["cobertura_arestas"],
            },
            "smoke": self.smoke,
            "meta": self.meta,
        }

    def save_json(self, path: str | Path, **kw) -> None:
        Path(path).write_text(json.dumps(self.to_dict(**kw), ensure_ascii=False))

    def save_html(self, path: str | Path, **kw) -> None:
        from .viz import render_html

        Path(path).write_text(render_html(self.to_dict(**kw)), encoding="utf-8")
