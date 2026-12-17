"""Relatório de métricas e gráfico da matriz de confusão."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # backend sem interface gráfica, adequado para scripts e testes

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .erros import DadosInvalidosError  # noqa: E402


class RelatorioTriagem:
    """Grava métricas em JSON e a matriz de confusão em PNG."""

    def __init__(self, pasta_saida: str | Path) -> None:
        self.pasta = Path(pasta_saida)
        self.pasta.mkdir(parents=True, exist_ok=True)

    def salvar_matriz_confusao(self, matriz: list[list[int]], rotulos: list[str]) -> Path:
        valores = np.asarray(matriz)
        if valores.ndim != 2 or valores.shape[0] != valores.shape[1] or valores.shape[0] != len(rotulos):
            raise DadosInvalidosError("A matriz de confusão deve ser quadrada e ter um rótulo por linha.")

        figura, eixo = plt.subplots(figsize=(7, 6))
        imagem = eixo.imshow(valores, cmap="Blues")
        eixo.set_xticks(range(len(rotulos)), labels=rotulos, rotation=35, ha="right")
        eixo.set_yticks(range(len(rotulos)), labels=rotulos)
        eixo.set_xlabel("Categoria prevista")
        eixo.set_ylabel("Categoria real")
        eixo.set_title("Matriz de confusão (dados sintéticos, conjunto de teste)")
        limite = valores.max() / 2 if valores.max() > 0 else 0
        for i in range(valores.shape[0]):
            for j in range(valores.shape[1]):
                cor = "white" if valores[i, j] > limite else "black"
                eixo.text(j, i, int(valores[i, j]), ha="center", va="center", color=cor)
        figura.colorbar(imagem, ax=eixo, shrink=0.8)
        figura.tight_layout()
        caminho = self.pasta / "matriz_confusao.png"
        figura.savefig(caminho, dpi=120)
        plt.close(figura)
        return caminho

    def salvar_metricas(self, conteudo: dict) -> Path:
        caminho = self.pasta / "metricas.json"
        caminho.write_text(
            json.dumps(conteudo, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
        )
        return caminho
