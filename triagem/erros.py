"""Exceções específicas do projeto."""


class TriagemError(Exception):
    """Erro base do projeto."""


class DadosInvalidosError(TriagemError):
    """Dados ausentes, vazios ou fora do esquema esperado."""


class ModeloNaoTreinadoError(TriagemError):
    """O modelo foi usado antes de ser treinado ou o arquivo salvo não existe."""


class BancoDadosError(TriagemError):
    """Falha ao ler ou gravar no SQLite."""
