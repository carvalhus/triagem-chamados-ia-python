import pandas as pd
import pytest

from triagem.erros import DadosInvalidosError, ModeloNaoTreinadoError
from triagem.gerador import CATEGORIAS, GeradorChamados
from triagem.modelo import ClassificadorChamados


def test_treino_devolve_metricas_coerentes(dados_treino):
    metricas = ClassificadorChamados(semente=11).treinar(dados_treino, proporcao_teste=0.25)
    assert metricas["n_treino"] + metricas["n_teste"] == len(dados_treino)
    assert 0.0 <= metricas["acuracia"] <= 1.0
    assert metricas["acuracia"] >= 0.80
    assert metricas["f1_macro"] >= 0.75
    assert sorted(metricas["rotulos"]) == sorted(CATEGORIAS)
    assert sum(sum(linha) for linha in metricas["matriz_confusao"]) == metricas["n_teste"]


def test_desempenho_em_dados_novos(modelo_treinado):
    novos = GeradorChamados(semente=999).gerar(300)
    previstos = modelo_treinado.prever(novos["texto"].tolist())
    acuracia = (pd.Series(previstos) == novos["categoria"]).mean()
    assert acuracia >= 0.80


def test_prever_antes_de_treinar_levanta_erro():
    with pytest.raises(ModeloNaoTreinadoError):
        ClassificadorChamados().prever(["esqueci minha senha"])


def test_frases_obvias_sao_classificadas_corretamente(modelo_treinado):
    textos = [
        "esqueci a senha da minha conta",
        "cobrança duplicada no cartão",
        "a vpn não conecta de casa",
        "o monitor não liga",
        "erro ao instalar o programa",
    ]
    esperado = ["Acesso e Senha", "Faturamento", "Rede e Conexão", "Hardware", "Instalação de Software"]
    assert modelo_treinado.prever(textos) == esperado


def test_confianca_entre_zero_e_um(modelo_treinado):
    pares = modelo_treinado.prever_com_confianca(["a internet caiu no escritório", "monitor sem imagem"])
    assert len(pares) == 2
    for categoria, confianca in pares:
        assert categoria in CATEGORIAS
        assert 0.0 <= confianca <= 1.0


def test_acentos_nao_alteram_a_previsao(modelo_treinado):
    com_acento = modelo_treinado.prever(["a conexão cai a cada poucos minutos"])
    sem_acento = modelo_treinado.prever(["a conexao cai a cada poucos minutos"])
    assert com_acento == sem_acento


def test_termos_importantes_por_categoria(modelo_treinado):
    termos = modelo_treinado.termos_importantes(3)
    assert set(termos) == set(CATEGORIAS)
    assert all(len(lista) == 3 for lista in termos.values())


def test_termos_importantes_com_n_invalido(modelo_treinado):
    with pytest.raises(DadosInvalidosError):
        modelo_treinado.termos_importantes(0)


def test_salvar_e_carregar_mantem_previsoes(tmp_path, modelo_treinado):
    caminho = modelo_treinado.salvar(tmp_path / "pasta" / "modelo.joblib")
    carregado = ClassificadorChamados.carregar(caminho)
    textos = ["a impressora não imprime", "preciso da segunda via do boleto"]
    assert carregado.prever(textos) == modelo_treinado.prever(textos)


def test_carregar_arquivo_inexistente(tmp_path):
    with pytest.raises(ModeloNaoTreinadoError):
        ClassificadorChamados.carregar(tmp_path / "nao_existe.joblib")


def test_salvar_sem_treinar_levanta_erro(tmp_path):
    with pytest.raises(ModeloNaoTreinadoError):
        ClassificadorChamados().salvar(tmp_path / "x.joblib")


def test_treinar_sem_colunas_obrigatorias():
    with pytest.raises(DadosInvalidosError):
        ClassificadorChamados().treinar(pd.DataFrame({"texto": ["a", "b"]}))


def test_treinar_com_uma_unica_categoria():
    df = pd.DataFrame({"texto": ["a", "b", "c", "d"], "categoria": ["X"] * 4})
    with pytest.raises(DadosInvalidosError):
        ClassificadorChamados().treinar(df)


@pytest.mark.parametrize("proporcao", [0.0, 1.0, 1.5])
def test_proporcao_de_teste_invalida(dados_treino, proporcao):
    with pytest.raises(DadosInvalidosError):
        ClassificadorChamados().treinar(dados_treino, proporcao_teste=proporcao)


@pytest.mark.parametrize("textos", [[], [""], ["   "], [None], "texto solto"])
def test_textos_invalidos_levantam_erro(modelo_treinado, textos):
    with pytest.raises(DadosInvalidosError):
        modelo_treinado.prever(textos)
