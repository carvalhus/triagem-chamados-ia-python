"""Classificador de texto: TF-IDF com regressão logística (scikit-learn)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .erros import DadosInvalidosError, ModeloNaoTreinadoError


class ClassificadorChamados:
    """Aprende a categoria de um chamado a partir do texto."""

    def __init__(self, semente: int = 42) -> None:
        self.semente = semente
        self.pipeline = Pipeline(
            [
                ("tfidf", TfidfVectorizer(strip_accents="unicode", lowercase=True, ngram_range=(1, 2))),
                ("clf", LogisticRegression(max_iter=1000, random_state=semente)),
            ]
        )
        self._treinado = False

    def _exigir_treinado(self) -> None:
        if not self._treinado:
            raise ModeloNaoTreinadoError("Treine ou carregue o modelo antes de usar.")

    @staticmethod
    def _validar_textos(textos: list[str]) -> None:
        if not isinstance(textos, (list, tuple)) or len(textos) == 0:
            raise DadosInvalidosError("Informe uma lista não vazia de textos.")
        if any(not isinstance(t, str) or not t.strip() for t in textos):
            raise DadosInvalidosError("Todos os textos devem ser strings não vazias.")

    def treinar(self, df: pd.DataFrame, proporcao_teste: float = 0.25) -> dict:
        """Treina com uma parte dos dados e mede o desempenho na parte reservada."""
        if not {"texto", "categoria"}.issubset(df.columns):
            raise DadosInvalidosError("O DataFrame precisa das colunas 'texto' e 'categoria'.")
        if not 0.0 < proporcao_teste < 1.0:
            raise DadosInvalidosError("proporcao_teste deve estar entre 0 e 1 (exclusive).")
        if df["categoria"].nunique() < 2:
            raise DadosInvalidosError("São necessárias ao menos duas categorias para treinar.")
        self._validar_textos(df["texto"].tolist())

        x_treino, x_teste, y_treino, y_teste = train_test_split(
            df["texto"],
            df["categoria"],
            test_size=proporcao_teste,
            stratify=df["categoria"],
            random_state=self.semente,
        )
        self.pipeline.fit(x_treino, y_treino)
        self._treinado = True

        previsto = self.pipeline.predict(x_teste)
        rotulos = list(self.pipeline.named_steps["clf"].classes_)
        return {
            "n_treino": int(len(x_treino)),
            "n_teste": int(len(x_teste)),
            "acuracia": round(float(accuracy_score(y_teste, previsto)), 4),
            "f1_macro": round(float(f1_score(y_teste, previsto, average="macro")), 4),
            "relatorio": classification_report(y_teste, previsto, output_dict=True, zero_division=0),
            "rotulos": rotulos,
            "matriz_confusao": confusion_matrix(y_teste, previsto, labels=rotulos).tolist(),
        }

    def prever(self, textos: list[str]) -> list[str]:
        """Devolve a categoria prevista para cada texto."""
        self._exigir_treinado()
        self._validar_textos(textos)
        return [str(c) for c in self.pipeline.predict(list(textos))]

    def prever_com_confianca(self, textos: list[str]) -> list[tuple[str, float]]:
        """Devolve pares (categoria, probabilidade da categoria escolhida)."""
        self._exigir_treinado()
        self._validar_textos(textos)
        probabilidades = self.pipeline.predict_proba(list(textos))
        classes = self.pipeline.named_steps["clf"].classes_
        indices = probabilidades.argmax(axis=1)
        return [
            (str(classes[i]), round(float(probabilidades[linha, i]), 4))
            for linha, i in enumerate(indices)
        ]

    def termos_importantes(self, n: int = 5) -> dict[str, list[str]]:
        """Termos que mais pesam a favor de cada categoria (explicabilidade simples)."""
        self._exigir_treinado()
        if n <= 0:
            raise DadosInvalidosError("n deve ser maior que zero.")
        nomes = np.array(self.pipeline.named_steps["tfidf"].get_feature_names_out())
        clf = self.pipeline.named_steps["clf"]
        return {
            str(classe): nomes[np.argsort(clf.coef_[i])[::-1][:n]].tolist()
            for i, classe in enumerate(clf.classes_)
        }

    def salvar(self, caminho: str | Path) -> Path:
        """Salva o modelo treinado. Carregue apenas arquivos gerados por você."""
        self._exigir_treinado()
        destino = Path(caminho)
        destino.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "semente": self.semente}, destino)
        return destino

    @classmethod
    def carregar(cls, caminho: str | Path) -> "ClassificadorChamados":
        """Carrega um modelo salvo com ``salvar``."""
        try:
            conteudo = joblib.load(caminho)
        except FileNotFoundError as exc:
            raise ModeloNaoTreinadoError(f"Arquivo de modelo não encontrado: {caminho}") from exc
        modelo = cls(semente=conteudo["semente"])
        modelo.pipeline = conteudo["pipeline"]
        modelo._treinado = True
        return modelo
