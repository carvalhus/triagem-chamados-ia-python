"""Executa o fluxo completo: gerar, treinar, avaliar, triar, gravar e relatar."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from triagem.erros import TriagemError
from triagem.gerador import GeradorChamados
from triagem.modelo import ClassificadorChamados
from triagem.relatorio import RelatorioTriagem
from triagem.repositorio import RepositorioChamados
from triagem.servico import ServicoTriagem


def criar_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Triagem de chamados com classificação de texto.")
    parser.add_argument("--treino", type=int, default=600, help="chamados sintéticos para treino e teste")
    parser.add_argument("--novos", type=int, default=120, help="chamados novos para triar")
    parser.add_argument("--semente", type=int, default=42, help="semente do gerador aleatório")
    parser.add_argument("--limite", type=float, default=0.70, help="confiança mínima para roteamento automático")
    parser.add_argument("--saida", default="saida", help="pasta onde os arquivos serão gravados")
    parser.add_argument("--texto", default=None, help="classifica um texto avulso ao final")
    return parser


def executar(args: argparse.Namespace) -> dict:
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)

    treino = GeradorChamados(semente=args.semente).gerar(args.treino)
    classificador = ClassificadorChamados(semente=args.semente)
    metricas = classificador.treinar(treino)
    classificador.salvar(saida / "modelo_chamados.joblib")

    novos = GeradorChamados(semente=args.semente + 1).gerar(args.novos)
    triados = ServicoTriagem(classificador, limite_confianca=args.limite).processar(
        novos[["id_chamado", "texto"]]
    )
    triados.to_csv(saida / "chamados_triados.csv", index=False)

    repositorio = RepositorioChamados(saida / "chamados.db")
    repositorio.salvar(triados)
    por_fila = repositorio.contagem_por_fila()
    por_prioridade = repositorio.contagem_por_prioridade()

    automaticos = triados["fila"] != "Revisão humana"
    acerto_automaticos = float(
        (triados.loc[automaticos, "categoria_prevista"] == novos.loc[automaticos, "categoria"]).mean()
        if automaticos.any()
        else 0.0
    )
    resumo = {
        "acuracia_teste": metricas["acuracia"],
        "f1_macro_teste": metricas["f1_macro"],
        "n_treino": metricas["n_treino"],
        "n_teste": metricas["n_teste"],
        "chamados_novos": int(len(triados)),
        "roteados_automaticamente": int(automaticos.sum()),
        "enviados_para_revisao_humana": int((~automaticos).sum()),
        "acerto_nos_roteados_automaticamente": round(acerto_automaticos, 4),
        "termos_importantes": classificador.termos_importantes(5),
    }

    relatorio = RelatorioTriagem(saida)
    relatorio.salvar_matriz_confusao(metricas["matriz_confusao"], metricas["rotulos"])
    relatorio.salvar_metricas({**resumo, "relatorio_por_categoria": metricas["relatorio"]})

    print("Desempenho no conjunto de teste (dados sintéticos)")
    print(f"  acurácia: {metricas['acuracia']}  |  F1 macro: {metricas['f1_macro']}")
    print("\nChamados novos por fila")
    print(por_fila.to_string(index=False))
    print("\nChamados novos por prioridade")
    print(por_prioridade.to_string(index=False))
    print(
        f"\nRoteados automaticamente: {resumo['roteados_automaticamente']} "
        f"(acerto: {resumo['acerto_nos_roteados_automaticamente']})"
    )
    print(f"Enviados para revisão humana: {resumo['enviados_para_revisao_humana']}")

    if args.texto:
        categoria, confianca = classificador.prever_com_confianca([args.texto])[0]
        print(f"\nTexto avulso: {args.texto!r}\n  categoria: {categoria} (confiança {confianca})")

    print(f"\nArquivos gerados em: {saida.resolve()}")
    return resumo


def main(argv: list[str] | None = None) -> int:
    args = criar_parser().parse_args(argv)
    try:
        executar(args)
    except TriagemError as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
