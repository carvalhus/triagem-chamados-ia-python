import pandas as pd
import pytest

from triagem.gerador import GeradorChamados
from triagem.modelo import ClassificadorChamados


@pytest.fixture(scope="session")
def dados_treino() -> pd.DataFrame:
    return GeradorChamados(semente=11).gerar(600)


@pytest.fixture(scope="session")
def modelo_treinado(dados_treino) -> ClassificadorChamados:
    modelo = ClassificadorChamados(semente=11)
    modelo.treinar(dados_treino)
    return modelo
