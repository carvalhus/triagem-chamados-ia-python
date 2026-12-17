"""Geração de chamados de suporte sintéticos, feitos a partir de frases-modelo."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .erros import DadosInvalidosError

MODELOS_DE_FRASE = {
    "Acesso e Senha": [
        "não consigo entrar no sistema com a minha senha",
        "esqueci a senha da minha conta",
        "conta bloqueada após várias tentativas de login",
        "preciso redefinir o acesso ao portal",
        "o token de autenticação não chega no celular",
    ],
    "Faturamento": [
        "a fatura veio com valor errado",
        "cobrança duplicada no cartão",
        "preciso da segunda via do boleto",
        "a nota fiscal não foi emitida",
        "o reembolso ainda não foi creditado",
    ],
    "Instalação de Software": [
        "erro ao instalar o programa no computador",
        "preciso de licença para instalar o editor",
        "a atualização do aplicativo falha no meio",
        "o instalador trava em cinquenta por cento",
        "como instalar a versão nova do sistema",
    ],
    "Rede e Conexão": [
        "a internet caiu no escritório",
        "a vpn não conecta de casa",
        "o wifi está muito lento hoje",
        "sem acesso à rede da empresa",
        "a conexão cai a cada poucos minutos",
    ],
    "Hardware": [
        "o monitor não liga",
        "o teclado está com teclas falhando",
        "o notebook esquenta muito e desliga",
        "a impressora não imprime",
        "o mouse parou de funcionar",
    ],
}

CATEGORIAS = list(MODELOS_DE_FRASE)

COMPLEMENTOS = [
    "por favor ajudem",
    "desde ontem",
    "isso é urgente",
    "preciso resolver hoje",
    "já tentei reiniciar",
    "acontece toda manhã",
    "",
]


class GeradorChamados:
    """Cria chamados fictícios rotulados.

    Com probabilidade ``ruido``, o texto mistura uma frase de outra categoria.
    Isso torna a tarefa menos trivial e produz alguns erros de classificação.
    O rótulo continua sendo o da frase principal.
    """

    def __init__(self, semente: int = 42, ruido: float = 0.15) -> None:
        if not 0.0 <= ruido <= 1.0:
            raise DadosInvalidosError("ruido deve estar entre 0 e 1.")
        self.semente = semente
        self.ruido = ruido

    def gerar(self, n_chamados: int = 600) -> pd.DataFrame:
        """Devolve um DataFrame com ``id_chamado``, ``texto`` e ``categoria``."""
        if n_chamados <= 0:
            raise DadosInvalidosError("n_chamados deve ser maior que zero.")

        rng = np.random.default_rng(self.semente)
        categorias = rng.choice(CATEGORIAS, size=n_chamados)
        textos = []
        for categoria in categorias:
            frase = str(rng.choice(MODELOS_DE_FRASE[categoria]))
            if rng.random() < self.ruido:
                outras = [c for c in CATEGORIAS if c != categoria]
                outra = str(rng.choice(outras))
                frase = f"{frase} e também {rng.choice(MODELOS_DE_FRASE[outra])}"
            complemento = str(rng.choice(COMPLEMENTOS))
            textos.append(f"{frase} {complemento}".strip())

        return pd.DataFrame(
            {
                "id_chamado": np.arange(1, n_chamados + 1),
                "texto": textos,
                "categoria": categorias,
            }
        )
