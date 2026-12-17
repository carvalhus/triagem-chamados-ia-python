# Triagem de Chamados de Suporte com IA Aplicada em Python

Projeto de demonstração de automação com classificação de texto (aprendizado de máquina clássico), feito com dados 100% sintéticos.

> **Aviso importante:** todos os chamados são fictícios e gerados por código a partir de frases-modelo. Este projeto foi criado em dezembro de 2026 para compor um portfólio técnico e didático. Não há cliente, empresa real, uso comercial ou histórico de produção associado a ele. Não utiliza nenhum modelo de linguagem de terceiros nem chamadas de API externas.

## Contexto

Centrais de suporte recebem mensagens livres de usuários e alguém precisa decidir para qual fila cada uma vai e com que urgência. Este projeto simula essa triagem inicial com um classificador de texto simples, regras transparentes de prioridade e um desvio para revisão humana quando o modelo tem pouca confiança.

## Problema

Dado um conjunto de chamados fictícios em português, o projeto precisa:

1. aprender a categoria de cada chamado (acesso, faturamento, instalação, rede ou hardware);
2. medir o desempenho em dados que o modelo não viu no treino;
3. triar chamados novos, definindo categoria, prioridade e fila;
4. enviar para revisão humana os casos de baixa confiança;
5. gravar o resultado em SQLite e gerar métricas e um gráfico.

## Tecnologias

- Python 3.10 ou superior
- Pandas e NumPy para manipulação de dados
- scikit-learn: `TfidfVectorizer` e `LogisticRegression`, dentro de um `Pipeline`
- SQLite (módulo `sqlite3`) e SQL para persistência e consultas
- Matplotlib para a matriz de confusão
- Pytest para os testes automatizados

## Participação

**Luis Felipe Carvalho** é o autor e responsável por este projeto de demonstração: definiu o escopo, desenvolveu o código e os testes e documentou o resultado. O desenvolvimento contou com apoio de um assistente de IA (Claude, da Anthropic).

## Resultado demonstrável

Ao executar `python main.py` com a semente padrão (42), nas versões de bibliotecas testadas, o programa produz:

- `saida/modelo_chamados.joblib`: o modelo treinado;
- `saida/chamados_triados.csv`: os chamados novos com categoria, confiança, prioridade e fila;
- `saida/chamados.db`: banco SQLite com a tabela `chamados_triados`;
- `saida/metricas.json`: métricas e termos mais importantes por categoria;
- `saida/matriz_confusao.png`: matriz de confusão do conjunto de teste;
- uma saída no terminal com métricas e contagens por fila e prioridade.

Valores observados na execução de referência:

| Medida | Valor |
|---|---|
| Acurácia no conjunto de teste (150 chamados) | 0,9467 |
| F1 macro no conjunto de teste | 0,9455 |
| Chamados novos triados | 120 |
| Roteados automaticamente (confiança de 0,70 ou mais) | 100 |
| Enviados para revisão humana | 20 |
| Acerto entre os roteados automaticamente | 1,00 |

**Como interpretar:** os números são altos porque os textos sintéticos vêm de um conjunto pequeno de frases-modelo. Em dados reais, o desempenho seria menor e dependeria de dados rotulados de verdade. O valor didático está no método: separar treino e teste, medir, explicar o modelo e usar um limiar de confiança para decidir quando a automação deve pedir ajuda humana.

## Estrutura do projeto

```text
triagem-chamados-ia-python/
├── main.py                  # fluxo completo e interface de linha de comando
├── requirements.txt
├── pytest.ini
├── .gitignore
├── README.md
├── triagem/
│   ├── __init__.py
│   ├── erros.py             # exceções do projeto
│   ├── gerador.py           # GeradorChamados: textos sintéticos rotulados
│   ├── modelo.py            # ClassificadorChamados: TF-IDF e regressão logística
│   ├── servico.py           # ServicoTriagem: categoria, prioridade e fila
│   ├── repositorio.py       # RepositorioChamados: SQLite e consultas SQL
│   └── relatorio.py         # RelatorioTriagem: JSON e matriz de confusão
└── tests/
    ├── conftest.py
    ├── test_gerador.py
    ├── test_modelo.py
    ├── test_servico_e_repositorio.py
    └── test_relatorio_e_main.py
```

## Como executar

1. Instale o Python 3.10 ou superior e o Git.
2. Clone o repositório e entre na pasta:

   ```bash
   git clone https://github.com/carvalhus/triagem-chamados-ia-python.git
   cd triagem-chamados-ia-python
   ```

3. Crie e ative um ambiente virtual:

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Linux e macOS
   .venv\Scripts\activate           # Windows
   ```

4. Instale as dependências:

   ```bash
   pip install -r requirements.txt
   ```

5. Execute o projeto:

   ```bash
   python main.py
   ```

   Opções disponíveis: `--treino 800`, `--novos 200`, `--semente 7`, `--limite 0.8`, `--saida outra_pasta` e `--texto "a vpn não conecta"` para classificar um texto avulso.

6. Execute os testes:

   ```bash
   pytest
   ```

   A suíte tem 55 testes e deve terminar sem falhas.

## Decisões de projeto

- **IA aplicada simples e explicável:** TF-IDF com regressão logística, sem dependência de serviços externos. A função `termos_importantes` mostra quais termos pesam em cada categoria.
- **Humano no circuito:** abaixo do limiar de confiança, o chamado vai para a fila "Revisão humana".
- **Regras de prioridade separadas do modelo:** a função `definir_prioridade` é determinística e testada.
- **POO e modularização:** gerador, modelo, serviço, repositório e relatório são classes separadas.
- **Tratamento de exceções:** erros próprios (`DadosInvalidosError`, `ModeloNaoTreinadoError`, `BancoDadosError`) e códigos de saída no terminal.
- **Segurança do modelo salvo:** arquivos `.joblib` devem ser carregados somente quando foram gerados por você.

## Limitações

- Dados sintéticos e vocabulário pequeno. As métricas não representam um cenário real.
- O rótulo de um chamado com duas frases mistas é o da frase principal, o que gera erros esperados.
- Não há ajuste de hiperparâmetros nem validação cruzada.

## Possíveis evoluções

- Comparar com outros classificadores e usar validação cruzada.
- Expor o serviço por uma API REST.
- Integração contínua com GitHub Actions executando o `pytest`.
