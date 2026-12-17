import json

import pytest

from main import main
from triagem.erros import DadosInvalidosError
from triagem.relatorio import RelatorioTriagem


def test_matriz_de_confusao_gera_png(tmp_path):
    caminho = RelatorioTriagem(tmp_path).salvar_matriz_confusao([[5, 1], [0, 4]], ["A", "B"])
    assert caminho.exists()
    assert caminho.stat().st_size > 1000


def test_matriz_nao_quadrada_levanta_erro(tmp_path):
    with pytest.raises(DadosInvalidosError):
        RelatorioTriagem(tmp_path).salvar_matriz_confusao([[1, 2, 3], [4, 5, 6]], ["A", "B"])


def test_rotulos_incompativeis_levantam_erro(tmp_path):
    with pytest.raises(DadosInvalidosError):
        RelatorioTriagem(tmp_path).salvar_matriz_confusao([[1, 0], [0, 1]], ["A"])


def test_metricas_sao_gravadas_em_json(tmp_path):
    caminho = RelatorioTriagem(tmp_path).salvar_metricas({"acuracia": 0.9, "nome": "teste"})
    assert json.loads(caminho.read_text(encoding="utf-8"))["acuracia"] == 0.9


def test_fluxo_completo_gera_arquivos_e_metricas(tmp_path, capsys):
    codigo = main(
        ["--treino", "400", "--novos", "50", "--saida", str(tmp_path), "--texto", "o wifi está lento"]
    )
    assert codigo == 0
    for nome in ["modelo_chamados.joblib", "chamados_triados.csv", "chamados.db", "matriz_confusao.png", "metricas.json"]:
        assert (tmp_path / nome).exists(), nome
    metricas = json.loads((tmp_path / "metricas.json").read_text(encoding="utf-8"))
    assert metricas["acuracia_teste"] >= 0.80
    assert metricas["chamados_novos"] == 50
    assert metricas["roteados_automaticamente"] + metricas["enviados_para_revisao_humana"] == 50
    saida = capsys.readouterr().out
    assert "Rede e Conexão" in saida


def test_fluxo_completo_e_reproduzivel(tmp_path):
    argumentos = ["--treino", "300", "--novos", "40", "--semente", "8"]
    main([*argumentos, "--saida", str(tmp_path / "a")])
    main([*argumentos, "--saida", str(tmp_path / "b")])
    a = (tmp_path / "a" / "chamados_triados.csv").read_text(encoding="utf-8")
    b = (tmp_path / "b" / "chamados_triados.csv").read_text(encoding="utf-8")
    assert a == b


def test_quantidade_invalida_retorna_codigo_de_erro(tmp_path, capsys):
    codigo = main(["--treino", "0", "--saida", str(tmp_path)])
    assert codigo == 1
    assert "Erro" in capsys.readouterr().err
