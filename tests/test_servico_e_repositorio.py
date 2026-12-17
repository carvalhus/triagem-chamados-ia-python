import pandas as pd
import pytest

from triagem.erros import BancoDadosError, DadosInvalidosError
from triagem.gerador import CATEGORIAS, GeradorChamados
from triagem.repositorio import RepositorioChamados
from triagem.servico import FILA_REVISAO, ServicoTriagem, definir_prioridade


@pytest.fixture
def novos() -> pd.DataFrame:
    return GeradorChamados(semente=77).gerar(60)[["id_chamado", "texto"]]


@pytest.mark.parametrize(
    "texto, categoria, esperado",
    [
        ("isso é urgente", "Hardware", "Alta"),
        ("A INTERNET CAIU", "Rede e Conexão", "Alta"),
        ("a vpn está lenta", "Rede e Conexão", "Média"),
        ("esqueci a senha", "Acesso e Senha", "Média"),
        ("a nota fiscal não foi emitida", "Faturamento", "Baixa"),
    ],
)
def test_regras_de_prioridade(texto, categoria, esperado):
    assert definir_prioridade(texto, categoria) == esperado


def test_processar_adiciona_colunas_e_mantem_quantidade(modelo_treinado, novos):
    resultado = ServicoTriagem(modelo_treinado).processar(novos)
    assert len(resultado) == len(novos)
    for coluna in ["categoria_prevista", "confianca", "prioridade", "fila"]:
        assert coluna in resultado.columns
    assert set(resultado["prioridade"]).issubset({"Alta", "Média", "Baixa"})
    assert set(resultado["categoria_prevista"]).issubset(set(CATEGORIAS))


def test_limite_maximo_envia_tudo_para_revisao_humana(modelo_treinado, novos):
    resultado = ServicoTriagem(modelo_treinado, limite_confianca=1.0).processar(novos)
    assert (resultado["fila"] == FILA_REVISAO).all()


def test_limite_zero_nunca_envia_para_revisao_humana(modelo_treinado, novos):
    resultado = ServicoTriagem(modelo_treinado, limite_confianca=0.0).processar(novos)
    assert (resultado["fila"] == resultado["categoria_prevista"]).all()


def test_limite_de_confianca_invalido(modelo_treinado):
    with pytest.raises(DadosInvalidosError):
        ServicoTriagem(modelo_treinado, limite_confianca=1.5)


def test_processar_com_texto_vazio_levanta_erro(modelo_treinado):
    chamados = pd.DataFrame({"id_chamado": [1, 2], "texto": ["monitor não liga", "  "]})
    with pytest.raises(DadosInvalidosError):
        ServicoTriagem(modelo_treinado).processar(chamados)


def test_processar_com_texto_nulo_levanta_erro(modelo_treinado):
    chamados = pd.DataFrame({"id_chamado": [1, 2], "texto": ["monitor não liga", None]})
    with pytest.raises(DadosInvalidosError):
        ServicoTriagem(modelo_treinado).processar(chamados)


def test_processar_sem_colunas_obrigatorias(modelo_treinado):
    with pytest.raises(DadosInvalidosError):
        ServicoTriagem(modelo_treinado).processar(pd.DataFrame({"texto": ["a"]}))


def test_repositorio_grava_e_conta_por_fila(tmp_path, modelo_treinado, novos):
    triados = ServicoTriagem(modelo_treinado).processar(novos)
    repo = RepositorioChamados(tmp_path / "t.db")
    assert repo.salvar(triados) == len(triados)
    por_fila = repo.contagem_por_fila()
    assert int(por_fila["total"].sum()) == len(triados)
    por_prioridade = repo.contagem_por_prioridade()
    assert int(por_prioridade["total"].sum()) == len(triados)


def test_repositorio_regrava_substituindo_dados(tmp_path, modelo_treinado, novos):
    triados = ServicoTriagem(modelo_treinado).processar(novos)
    repo = RepositorioChamados(tmp_path / "t.db")
    repo.salvar(triados)
    repo.salvar(triados.head(5))
    assert int(repo.contagem_por_fila()["total"].sum()) == 5


def test_repositorio_com_colunas_ausentes(tmp_path):
    with pytest.raises(DadosInvalidosError):
        RepositorioChamados(tmp_path / "t.db").salvar(pd.DataFrame({"id_chamado": [1]}))


def test_repositorio_rejeita_confianca_fora_do_intervalo(tmp_path, modelo_treinado, novos):
    triados = ServicoTriagem(modelo_treinado).processar(novos).head(3).copy()
    triados.loc[triados.index[0], "confianca"] = 1.7
    with pytest.raises(BancoDadosError):
        RepositorioChamados(tmp_path / "t.db").salvar(triados)


def test_consulta_invalida_levanta_erro_de_banco(tmp_path, modelo_treinado, novos):
    repo = RepositorioChamados(tmp_path / "t.db")
    repo.salvar(ServicoTriagem(modelo_treinado).processar(novos))
    with pytest.raises(BancoDadosError):
        repo.consultar("SELECT * FROM tabela_inexistente")
