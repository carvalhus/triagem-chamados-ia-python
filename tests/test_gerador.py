import pandas as pd
import pytest

from triagem.erros import DadosInvalidosError
from triagem.gerador import CATEGORIAS, GeradorChamados


def test_gera_quantidade_e_colunas():
    df = GeradorChamados().gerar(100)
    assert len(df) == 100
    assert list(df.columns) == ["id_chamado", "texto", "categoria"]


def test_mesma_semente_gera_mesmos_dados():
    pd.testing.assert_frame_equal(GeradorChamados(semente=3).gerar(80), GeradorChamados(semente=3).gerar(80))


def test_sementes_diferentes_geram_dados_diferentes():
    a = GeradorChamados(semente=3).gerar(80)
    b = GeradorChamados(semente=4).gerar(80)
    assert not a["texto"].equals(b["texto"])


def test_categorias_validas_e_ids_unicos():
    df = GeradorChamados().gerar(300)
    assert set(df["categoria"]).issubset(set(CATEGORIAS))
    assert df["id_chamado"].is_unique
    assert (df["texto"].str.strip() != "").all()


def test_ruido_zero_nao_mistura_frases():
    df = GeradorChamados(ruido=0.0).gerar(200)
    assert not df["texto"].str.contains(" e também ", regex=False).any()


def test_ruido_alto_mistura_frases():
    df = GeradorChamados(ruido=1.0).gerar(200)
    assert df["texto"].str.contains(" e também ", regex=False).all()


@pytest.mark.parametrize("n", [0, -1])
def test_quantidade_invalida(n):
    with pytest.raises(DadosInvalidosError):
        GeradorChamados().gerar(n)


@pytest.mark.parametrize("ruido", [-0.1, 1.1])
def test_ruido_invalido(ruido):
    with pytest.raises(DadosInvalidosError):
        GeradorChamados(ruido=ruido)
