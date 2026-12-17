"""Serviço de triagem: categoria, prioridade e fila de atendimento."""

from __future__ import annotations

import pandas as pd

from .erros import DadosInvalidosError
from .modelo import ClassificadorChamados

TERMOS_URGENTES = ("urgente", "hoje", "caiu", "bloqueada", "parou")
CATEGORIAS_MEDIA_PRIORIDADE = {"Rede e Conexão", "Acesso e Senha"}
FILA_REVISAO = "Revisão humana"


def definir_prioridade(texto: str, categoria: str) -> str:
    """Regra simples e transparente de prioridade.

    Alta: o texto contém um termo de urgência.
    Média: categorias que costumam bloquear o trabalho (rede e acesso).
    Baixa: demais casos.
    """
    texto_minusculo = texto.lower()
    if any(termo in texto_minusculo for termo in TERMOS_URGENTES):
        return "Alta"
    if categoria in CATEGORIAS_MEDIA_PRIORIDADE:
        return "Média"
    return "Baixa"


class ServicoTriagem:
    """Classifica chamados novos e os encaminha para uma fila.

    Chamados com confiança abaixo de ``limite_confianca`` vão para revisão
    humana, em vez de serem roteados automaticamente.
    """

    def __init__(self, classificador: ClassificadorChamados, limite_confianca: float = 0.70) -> None:
        if not 0.0 <= limite_confianca <= 1.0:
            raise DadosInvalidosError("limite_confianca deve estar entre 0 e 1.")
        self.classificador = classificador
        self.limite_confianca = limite_confianca

    @staticmethod
    def _validar(chamados: pd.DataFrame) -> None:
        if not isinstance(chamados, pd.DataFrame) or chamados.empty:
            raise DadosInvalidosError("Informe um DataFrame não vazio de chamados.")
        if not {"id_chamado", "texto"}.issubset(chamados.columns):
            raise DadosInvalidosError("O DataFrame precisa das colunas 'id_chamado' e 'texto'.")
        if chamados["texto"].isna().any() or (chamados["texto"].astype(str).str.strip() == "").any():
            raise DadosInvalidosError("Há chamados com texto vazio ou nulo.")

    def processar(self, chamados: pd.DataFrame) -> pd.DataFrame:
        """Devolve os chamados com categoria prevista, confiança, prioridade e fila."""
        self._validar(chamados)
        textos = chamados["texto"].astype(str).tolist()
        previsoes = self.classificador.prever_com_confianca(textos)

        resultado = chamados[["id_chamado", "texto"]].copy().reset_index(drop=True)
        resultado["categoria_prevista"] = [categoria for categoria, _ in previsoes]
        resultado["confianca"] = [confianca for _, confianca in previsoes]
        resultado["prioridade"] = [
            definir_prioridade(texto, categoria)
            for texto, categoria in zip(resultado["texto"], resultado["categoria_prevista"])
        ]
        resultado["fila"] = resultado["categoria_prevista"].where(
            resultado["confianca"] >= self.limite_confianca, FILA_REVISAO
        )
        return resultado
