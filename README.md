# Dashboard de E-commerce | Projeto 2

Integrantes: Gabriel Willers Teixeira e Juan Pablo Correa

Projeto acadêmico da disciplina de **Análise de Dados e Probabilidade**, do curso de Engenharia da Computação do CESUPA.

Este trabalho dá continuidade ao Projeto 1, que abordou o tratamento e a análise exploratória de dados de e-commerce. Nesta segunda etapa, foram incorporados o Teorema de Bayes e dois algoritmos de classificação supervisionada a um dashboard interativo desenvolvido em Python.

## Objetivo

Investigar se as características de um pedido permitem estimar seu status final: concluído (`Completed`), cancelado (`Cancelled`) ou devolvido (`Returned`). O dashboard permite informar os atributos de um novo pedido, comparar as previsões dos três métodos e analisar seu desempenho em pedidos do conjunto de teste.

## Dataset e tratamento

A base fornecida possui 49.222 registros e 17 atributos. Após o tratamento, restaram **49.198 registros e 24 atributos**.

| Status | Pedidos | Proporção |
| --- | ---: | ---: |
| Completed | 45.253 | 91,98% |
| Cancelled | 2.437 | 4,95% |
| Returned | 1.508 | 3,07% |

Entre os tratamentos realizados estão:

- Verificação de valores ausentes e duplicatas;
- Remoção de 24 registros com quantidade menor ou igual a zero;
- Conversão das datas para o tipo `datetime`;
- Remoção da coluna redundante `OrderValue`;
- Criação de atributos temporais e financeiros;
- Identificação de outliers pelo intervalo interquartil (IQR), preservando valores extremos potencialmente legítimos;
- Criação de faixas etárias para a classificação.

**Fonte original do dataset:** a confirmar pela equipe. A origem, a licença e o caráter real dos dados precisam ser verificados antes da entrega e da publicação dos CSVs.

## Funcionalidades do dashboard

O dashboard está organizado em cinco abas:

| Aba | Funcionalidade |
| --- | --- |
| Visão geral | Indicadores-chave, evolução mensal, variações e distribuição por cidade. |
| Produtos e clientes | Análise de categorias, Pareto de produtos, segmentos e recorrência. |
| Operação | Distribuição dos status e relações entre descontos e quantidades. |
| Estatística | Histogramas, boxplots, média, mediana e matriz de correlação. |
| Probabilidade e classificação | Formulário de novo pedido, previsões, cálculo de Bayes e avaliação dos classificadores. |

A análise exploratória possui filtros de período, categoria, cidade, segmento, status e pagamento. Os filtros não alteram a base utilizada no treinamento dos classificadores.

## Metodologia de classificação

A variável-alvo é `Status`. Os três métodos recebem os mesmos seis atributos preditores: categoria do produto, forma de pagamento, segmento do cliente, quantidade, desconto e faixa etária (18–29, 30–44 e 45–65 anos).

### Métodos utilizados

- **Naive Bayes manual:** cálculo das probabilidades a priori, verossimilhanças e probabilidades a posteriori, com hipótese de independência condicional e suavização de Laplace. Não utiliza um classificador Naive Bayes pronto.
- **Árvore de decisão:** aprende regras de classificação a partir dos atributos. Utiliza profundidade máxima de 5 e mínimo de 100 amostras por folha.
- **Regressão logística:** aprende pesos associados aos atributos para realizar a classificação multiclasse.

A árvore e a regressão utilizam One-Hot Encoding e pesos de classe balanceados (`class_weight="balanced"`) para dar maior importância aos eventos raros. Suas pontuações não devem ser interpretadas como probabilidades calibradas de ocorrência.

### Treinamento e avaliação

A base foi dividida em aproximadamente 80% para treinamento (39.359 pedidos) e 20% para teste (9.839 pedidos), utilizando a primeira divisão de `StratifiedGroupKFold`, com cinco divisões, semente 42 e agrupamento por `CustomerID`. Assim, um mesmo cliente não aparece simultaneamente no treino e no teste.

O pedido hipotético inserido pelo usuário serve apenas para consultar os modelos já treinados. Ele não é adicionado ao dataset e não participa do cálculo das métricas.

## Resultados

| Método | Acurácia | Precisão macro | Recall macro | F1 macro |
| --- | ---: | ---: | ---: | ---: |
| Naive Bayes | 91,98% | 30,66% | 33,33% | 31,94% |
| Árvore de decisão | 19,32% | 33,65% | 34,93% | 14,65% |
| Regressão logística | 28,62% | 33,53% | 34,91% | 19,31% |

O baseline da classe majoritária é de 91,98% de acurácia. O Naive Bayes atingiu esse valor classificando todos os pedidos de teste como concluídos, sem identificar cancelamentos ou devoluções. A árvore e a regressão identificaram parte das classes minoritárias, porém produziram muitos falsos positivos.

As médias macro e as matrizes de confusão permitem avaliar o desempenho por classe sem depender exclusivamente da acurácia. Os resultados indicam que os atributos selecionados, nas configurações utilizadas, não foram suficientes para uma classificação confiável. O projeto possui finalidade acadêmica e não deve ser utilizado como ferramenta de decisão comercial.

## Tecnologias

Python · Pandas · NumPy · Plotly · Streamlit · Scikit-learn · Jinja2

## Estrutura do projeto

```text
projeto2/
├── app.py                 # Dashboard principal
├── classificacao.py       # Interface de probabilidade e classificação
├── modelos.py             # Treinamento, Bayes manual e avaliação
├── dados_tratados.csv     # Base utilizada pelo dashboard
├── requirements.txt       # Dependências
└── README.md              # Documentação
```

O notebook `Tratamento_Pronto.ipynb` e a base de entrada `clean_final_data(2).csv`, quando incluídos no repositório, documentam o tratamento realizado no Projeto 1. Não são necessários para executar o dashboard com a base tratada.

## Como executar

É necessário ter Python instalado e os arquivos acima na mesma pasta. Abra a pasta do projeto no VS Code e execute no terminal PowerShell:

```powershell
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

O dashboard será disponibilizado em [http://localhost:8501](http://localhost:8501).

Para utilizar a classificação, acesse a quinta aba, informe os atributos e clique em **Classificar pedido**. O treinamento é realizado automaticamente e reutilizado pelo cache do Streamlit; não é necessário executar os demais scripts separadamente.

Opcionalmente, para gerar os resultados dos modelos em arquivos CSV na pasta `resultados/`:

```powershell
py modelos.py
```

Em ambientes nos quais o comando `python` estiver configurado, ele pode ser utilizado no lugar de `py`. Para encerrar o dashboard, pressione `Ctrl+C` no terminal.

## Limitações

- Forte desbalanceamento entre as três classes;
- Baixa capacidade preditiva dos atributos selecionados;
- Inconsistências cronológicas nas datas de cadastro, excluídas dos preditores;
- Avaliação em uma única divisão de treino e teste, sem validação cruzada completa ou temporal;
- Origem e licença da base ainda não confirmadas.

## Uso de IA generativa

Foi utilizado apoio do ChatGPT na elaboração e organização do código, na documentação e na explicação dos conceitos e resultados. A declaração de uso de IA deve acompanhar a entrega acadêmica, detalhando os objetivos de aprendizado e as dificuldades efetivamente encontradas pela equipe. O dashboard não utiliza IA generativa para realizar as classificações.

## Integrantes

- [Nome completo do integrante 1]
- [Nome completo do integrante 2]
- [Nome completo do integrante 3]
