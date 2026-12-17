"""Persistência dos chamados triados em SQLite."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from .erros import BancoDadosError, DadosInvalidosError

COLUNAS = ["id_chamado", "texto", "categoria_prevista", "confianca", "prioridade", "fila"]

SQL_CRIAR_TABELA = """
CREATE TABLE IF NOT EXISTS chamados_triados (
    id_chamado INTEGER PRIMARY KEY,
    texto TEXT NOT NULL,
    categoria_prevista TEXT NOT NULL,
    confianca REAL NOT NULL CHECK (confianca BETWEEN 0 AND 1),
    prioridade TEXT NOT NULL,
    fila TEXT NOT NULL
)
"""

CONSULTA_POR_FILA = """
SELECT fila, COUNT(*) AS total, ROUND(AVG(confianca), 3) AS confianca_media
FROM chamados_triados
GROUP BY fila
ORDER BY total DESC, fila
"""

CONSULTA_POR_PRIORIDADE = """
SELECT prioridade, COUNT(*) AS total
FROM chamados_triados
GROUP BY prioridade
ORDER BY total DESC, prioridade
"""


class RepositorioChamados:
    """Grava e consulta chamados triados."""

    def __init__(self, caminho: str | Path) -> None:
        self.caminho = str(caminho)

    def _conectar(self) -> sqlite3.Connection:
        try:
            return sqlite3.connect(self.caminho)
        except sqlite3.Error as exc:
            raise BancoDadosError(f"Não foi possível abrir o banco: {exc}") from exc

    def salvar(self, chamados: pd.DataFrame) -> int:
        """Recria a tabela e grava os chamados triados. Retorna o total de linhas."""
        faltantes = set(COLUNAS) - set(chamados.columns)
        if faltantes:
            raise DadosInvalidosError(f"Colunas ausentes: {sorted(faltantes)}")

        conexao = self._conectar()
        try:
            with conexao:
                conexao.execute("DROP TABLE IF EXISTS chamados_triados")
                conexao.execute(SQL_CRIAR_TABELA)
                chamados[COLUNAS].to_sql("chamados_triados", conexao, if_exists="append", index=False)
        except (sqlite3.Error, pd.errors.DatabaseError, ValueError) as exc:
            raise BancoDadosError(f"Falha ao gravar chamados: {exc}") from exc
        finally:
            conexao.close()
        return len(chamados)

    def consultar(self, sql: str) -> pd.DataFrame:
        conexao = self._conectar()
        try:
            return pd.read_sql_query(sql, conexao)
        except (sqlite3.Error, pd.errors.DatabaseError) as exc:
            raise BancoDadosError(f"Falha na consulta: {exc}") from exc
        finally:
            conexao.close()

    def contagem_por_fila(self) -> pd.DataFrame:
        return self.consultar(CONSULTA_POR_FILA)

    def contagem_por_prioridade(self) -> pd.DataFrame:
        return self.consultar(CONSULTA_POR_PRIORIDADE)
