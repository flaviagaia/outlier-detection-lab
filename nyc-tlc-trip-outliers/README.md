# NYC TLC Trip Outliers

## PT-BR

Projeto de detecção de outliers sobre o dataset oficial `NYC TLC Yellow Taxi Trip Records`, usando um volume grande e operacionalmente complexo de corridas urbanas para comparar estatística robusta e técnicas de machine learning não supervisionado.

Observação importante:

- este projeto **não usa regressão linear**;
- o objetivo aqui não é prever um alvo contínuo;
- o foco é identificar corridas raras, incoerentes ou suspeitas a partir de diferentes detectores de anomalia.

## Fonte oficial dos dados

- [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- arquivo usado neste projeto: `yellow_tripdata_2024-01.parquet`
- link direto oficial: `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet`

O parquet oficial de janeiro de 2024 contém aproximadamente `2,964,624` corridas. Para tornar o laboratório reproduzível e viável localmente, o projeto gera uma amostra tratada de `200,000` registros.

## Objetivo do case

Encontrar corridas anômalas sob diferentes perspectivas:

- extremos estatísticos univariados;
- combinações multivariadas incomuns;
- anomalias locais por densidade;
- consenso entre métodos para priorização de revisão manual.

Exemplos de sinais suspeitos que o laboratório busca revelar:

- corridas com `trip_distance = 0` e valor total muito alto;
- velocidades implausíveis;
- gorjetas percentualmente extremas;
- combinações incomuns entre distância, duração e tarifa total.

## Resultado atual

Na configuração atual do projeto:

- `Rows analyzed`: `200,000`
- `IQR outliers`: `31,244`
- `Modified Z-score outliers`: `30,199`
- `Isolation Forest outliers`: `4,000`
- `LOF outliers`: `500`
- `Consensus outliers (3+ methods)`: `4,142`

Leitura prática:

- cerca de `15.62%` da amostra foi marcada por `IQR`;
- cerca de `15.10%` foi marcada por `Modified Z-score`;
- `Isolation Forest` marcou `2%` da base, coerente com `contamination=0.02`;
- `LOF` foi executado sobre uma subamostra de `25,000` linhas por custo computacional e também marcou `2%` dessa subamostra;
- o conjunto com `3+` votos reduz o ruído e funciona como recorte mais conservador para investigação.

## O que é outlier detection

Outlier detection é o processo de identificar observações que se desviam de forma relevante do comportamento esperado dos dados.

Dependendo do contexto, um outlier pode significar:

- erro de entrada ou medição;
- evento raro, porém válido;
- fraude;
- problema operacional;
- mudança de regime do sistema observado.

Nesse projeto, o objetivo não é afirmar que todo outlier é “erro”, e sim produzir sinais úteis para auditoria e exploração analítica.

## Métodos usados

### `IQR`

Método estatístico baseado no intervalo interquartil:

```text
IQR = Q3 - Q1
```

Faixa esperada:

```text
[Q1 - 1.5 * IQR, Q3 + 1.5 * IQR]
```

Valores fora dessa faixa são candidatos a outlier.

Por que ele é útil:

- não assume normalidade;
- é simples de interpretar;
- funciona bem para extremos univariados.

### `Modified Z-score`

Versão robusta do z-score, baseada em mediana e `MAD`:

```text
Modified Z = 0.6745 * (x - median) / MAD
```

Onde:

```text
MAD = median(|x - median(x)|)
```

No projeto, o limiar clássico usado é `3.5`.

Por que ele é útil:

- é mais robusto a caudas longas;
- usa mediana em vez de média;
- se comporta melhor quando os próprios dados já contêm extremos.

### `Isolation Forest`

Algoritmo de machine learning não supervisionado que isola observações através de árvores aleatórias.

Intuição:

- pontos normais exigem mais divisões para serem isolados;
- pontos raros ou extremos tendem a ser isolados rapidamente;
- quanto menor o caminho médio até o isolamento, maior a chance de anomalia.

Matematicamente, o score deriva do comprimento médio do caminho de isolamento ao longo da floresta.

### `Local Outlier Factor (LOF)`

Método baseado em densidade local.

Ele compara a densidade de um ponto com a densidade de seus vizinhos:

- se a densidade do ponto for muito menor que a da vizinhança;
- o score de anomalia aumenta.

O `LOF` é especialmente útil quando o comportamento “normal” depende do contexto local do espaço de features.

## Por que comparar métodos diferentes

Cada detector captura uma noção diferente de anomalia:

- `IQR` e `Modified Z-score`: extremos em uma variável por vez;
- `Isolation Forest`: anomalias multivariadas globais;
- `LOF`: anomalias locais por densidade.

Em datasets grandes e confusos, combinar detectores é mais informativo do que confiar em um único método.

## Sinais analisados

O pipeline trabalha com variáveis originais e derivadas:

- `passenger_count`
- `trip_distance`
- `trip_duration_minutes`
- `fare_amount`
- `tip_amount`
- `total_amount`
- `speed_mph`
- `tip_pct`
- `pickup_hour`
- `pickup_dayofweek`

As variáveis derivadas traduzem regras implícitas de negócio, como:

- velocidade razoável para corrida urbana;
- relação entre tarifa e distância;
- relação entre gorjeta e tarifa;
- variação por horário e dia da semana.

## Técnicas usadas no projeto

- leitura de `Parquet` oficial
- amostragem reproduzível em grande volume
- limpeza de registros fisicamente impossíveis
- `feature engineering` temporal e operacional
- detecção estatística robusta
- detecção de anomalias com machine learning não supervisionado
- escalonamento robusto com `RobustScaler`
- comparação e consenso entre detectores
- export de exemplos extremos para auditoria manual

## Bibliotecas, ferramentas e por que foram usadas

- `pandas`
  Para leitura, transformação e amostragem do dataset.
- `numpy`
  Para cálculos numéricos usados nos scores robustos.
- `pyarrow`
  Para leitura eficiente do parquet oficial.
- `scikit-learn`
  Para `IsolationForest`, `LocalOutlierFactor` e `RobustScaler`.
- `matplotlib`
  Para boxplots, gráficos comparativos e dispersão.
- `Python 3`
  Linguagem principal do projeto.
- `curl`
  Para download reproduzível do arquivo oficial da TLC.
- `Git / GitHub`
  Para versionamento e apresentação do case.

## Pipeline técnico

1. ler o parquet oficial da TLC;
2. selecionar colunas relevantes para auditoria;
3. calcular duração da corrida;
4. calcular velocidade média e `%` de gorjeta;
5. filtrar registros impossíveis ou extremamente inválidos;
6. gerar amostra reproduzível de `200,000` linhas;
7. aplicar `IQR` e `Modified Z-score` em variáveis críticas;
8. aplicar `Isolation Forest` em variáveis escaladas com `RobustScaler`;
9. aplicar `LOF` em subamostra menor por custo computacional;
10. contar outliers por método e medir consenso;
11. salvar gráficos e exemplos extremos.

Escolhas técnicas importantes:

- `RobustScaler` foi usado porque a base já contém assimetria e extremos;
- `LOF` foi executado em subamostra por custo computacional;
- o consenso entre métodos ajuda a separar ruído estatístico de sinais mais consistentes.

## Visualizações

Contagem de outliers por método:

![Outlier counts](./assets/outlier_counts.png)

Dispersão de `trip_distance` vs `total_amount` com destaque para anomalias do `Isolation Forest`:

![Isolation Forest scatter](./assets/isolation_forest_scatter.png)

Boxplots das variáveis centrais:

![Boxplots key variables](./assets/boxplots_key_variables.png)

Leitura dos boxplots:

- `trip_distance`, `trip_duration_minutes` e `total_amount` exibem caudas longas;
- `tip_pct` é fortemente assimétrico;
- isso mostra por que média e desvio padrão sozinhos não resumem bem a base.

## Interpretação dos exemplos extremos

Entre os exemplos mais extremos encontrados, apareceram casos como:

- corridas com `trip_distance = 0` e `total_amount` acima de `250`;
- corridas acima de `50` milhas com valores altos;
- corridas com velocidade implícita acima de `50 mph`;
- corridas com `%` de gorjeta muito acima do comportamento típico.

Esse tipo de saída é útil para:

- auditoria operacional;
- investigação de qualidade de dados;
- revisão de cobranças anômalas;
- priorização de revisão manual.

## Estrutura do projeto

- [src/data_pipeline.py](./src/data_pipeline.py): construção da amostra de análise
- [src/outlier_analysis.py](./src/outlier_analysis.py): detectores, consenso e artefatos
- [main.py](./main.py): execução principal
- [tests/test_pipeline.py](./tests/test_pipeline.py): testes automatizados
- [scripts/prepare_dataset.py](./scripts/prepare_dataset.py): preparação da base a partir do parquet oficial

## Como executar

```bash
cd "nyc-tlc-trip-outliers"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
curl -L -o data/yellow_tripdata_2024-01.parquet https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet
python3 scripts/prepare_dataset.py
python3 main.py
python3 -m unittest discover -s tests -v
```

## Como adaptar para outros contextos

Esse laboratório pode ser adaptado para:

- transações financeiras
- telemetria industrial
- logística e supply chain
- dados hospitalares
- fraude em e-commerce

Basta trocar:

- os sinais operacionais;
- os limites de limpeza;
- as variáveis usadas nos detectores;
- e os critérios de revisão manual.

---

## EN

Outlier detection project built on the official `NYC TLC Yellow Taxi Trip Records` dataset, using a large and operationally complex urban mobility dataset to compare robust statistics and unsupervised machine learning techniques.

Important note:

- this project **does not use linear regression**;
- the goal is not to predict a continuous target;
- the focus is to identify rare, inconsistent, or suspicious trips through different anomaly detectors.

## Official data source

- [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- file used in this project: `yellow_tripdata_2024-01.parquet`
- official direct link: `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet`

The official January 2024 parquet contains approximately `2,964,624` trips. To keep the lab reproducible and feasible locally, the project builds a cleaned sample of `200,000` records.

## Project goal

Identify anomalous trips from multiple perspectives:

- univariate statistical extremes;
- unusual multivariate combinations;
- local density anomalies;
- detector consensus for manual-review prioritization.

Examples of suspicious signals the lab is designed to reveal:

- trips with `trip_distance = 0` and very high total amount;
- implausible speeds;
- extreme tip percentages;
- unusual combinations of distance, duration, and total fare.

## Current result

In the current configuration:

- `Rows analyzed`: `200,000`
- `IQR outliers`: `31,244`
- `Modified Z-score outliers`: `30,199`
- `Isolation Forest outliers`: `4,000`
- `LOF outliers`: `500`
- `Consensus outliers (3+ methods)`: `4,142`

Practical reading:

- roughly `15.62%` of the sample was flagged by `IQR`;
- roughly `15.10%` was flagged by `Modified Z-score`;
- `Isolation Forest` flagged `2%` of the dataset, consistent with `contamination=0.02`;
- `LOF` was run on a `25,000`-row sub-sample due to computational cost and also flagged `2%` of that subset;
- the `3+` vote set reduces noise and acts as a more conservative review slice.

## What outlier detection is

Outlier detection is the process of identifying observations that deviate meaningfully from expected behavior in the data.

Depending on context, an outlier may indicate:

- input or measurement error;
- a rare but valid event;
- fraud;
- an operational issue;
- a regime change in the observed system.

In this project, the goal is not to assume every outlier is an “error”, but to produce useful signals for audit and exploratory analysis.

## Methods used

### `IQR`

Statistical method based on the interquartile range:

```text
IQR = Q3 - Q1
```

Expected interval:

```text
[Q1 - 1.5 * IQR, Q3 + 1.5 * IQR]
```

Values outside that range become outlier candidates.

Why it is useful:

- it does not assume normality;
- it is easy to interpret;
- it works well for univariate extremes.

### `Modified Z-score`

Robust version of z-score based on the median and `MAD`:

```text
Modified Z = 0.6745 * (x - median) / MAD
```

Where:

```text
MAD = median(|x - median(x)|)
```

This project uses the classic threshold of `3.5`.

Why it is useful:

- it is more robust to long tails;
- it uses the median instead of the mean;
- it behaves better when the dataset already contains extreme values.

### `Isolation Forest`

Unsupervised machine learning algorithm that isolates observations through random trees.

Intuition:

- normal points require more splits to be isolated;
- rare or extreme points tend to be isolated quickly;
- the shorter the average isolation path, the higher the anomaly likelihood.

Mathematically, the score derives from the average isolation path length across the forest.

### `Local Outlier Factor (LOF)`

Density-based method.

It compares the density of a point against the density of its neighbors:

- if the point is much less dense than its neighborhood;
- the anomaly score increases.

`LOF` is especially useful when “normal” behavior depends on local feature-space context.

## Why compare different methods

Each detector captures a different notion of anomaly:

- `IQR` and `Modified Z-score`: extremes in one variable at a time;
- `Isolation Forest`: global multivariate anomalies;
- `LOF`: local density anomalies.

On large and messy datasets, combining detectors is more informative than trusting a single method.

## Signals analyzed

The pipeline uses original and derived variables:

- `passenger_count`
- `trip_distance`
- `trip_duration_minutes`
- `fare_amount`
- `tip_amount`
- `total_amount`
- `speed_mph`
- `tip_pct`
- `pickup_hour`
- `pickup_dayofweek`

The derived variables encode implicit business rules such as:

- reasonable speed for an urban taxi trip;
- relationship between fare and distance;
- relationship between tip and fare;
- hour-of-day and weekday behavior.

## Techniques used in the project

- official `Parquet` ingestion
- reproducible large-scale sampling
- filtering of physically impossible records
- temporal and operational feature engineering
- robust statistical detection
- unsupervised anomaly detection with machine learning
- `RobustScaler` preprocessing
- detector comparison and consensus
- export of extreme examples for manual audit

## Libraries, tools, and why they were used

- `pandas`
  For reading, transforming, and sampling the dataset.
- `numpy`
  For numeric operations behind robust statistical scores.
- `pyarrow`
  For efficient parquet ingestion.
- `scikit-learn`
  For `IsolationForest`, `LocalOutlierFactor`, and `RobustScaler`.
- `matplotlib`
  For boxplots, comparative plots, and scatter visualizations.
- `Python 3`
  Main implementation language.
- `curl`
  For reproducible download of the official TLC file.
- `Git / GitHub`
  For versioning and presentation.

## Technical pipeline

1. read the official TLC parquet;
2. select audit-relevant columns;
3. compute trip duration;
4. compute average speed and tip percentage;
5. filter impossible or severely invalid records;
6. create a reproducible `200,000`-row sample;
7. apply `IQR` and `Modified Z-score` to critical variables;
8. apply `Isolation Forest` to `RobustScaler`-scaled variables;
9. apply `LOF` on a smaller sample due to computational cost;
10. count outliers by method and measure consensus;
11. save plots and extreme examples.

Important technical choices:

- `RobustScaler` was used because the dataset already contains asymmetry and extremes;
- `LOF` was run on a sub-sample due to computational cost;
- detector consensus helps separate statistical noise from stronger suspicious signals.

## Visualizations

Outlier counts by method:

![Outlier counts](./assets/outlier_counts.png)

Scatter of `trip_distance` vs `total_amount`, highlighting `Isolation Forest` anomalies:

![Isolation Forest scatter](./assets/isolation_forest_scatter.png)

Boxplots of the key variables:

![Boxplots key variables](./assets/boxplots_key_variables.png)

Reading the boxplots:

- `trip_distance`, `trip_duration_minutes`, and `total_amount` have long tails;
- `tip_pct` is strongly skewed;
- this shows why mean and standard deviation alone are not enough to summarize the dataset.

## Interpreting the extreme examples

Among the most extreme examples found, the project surfaced cases such as:

- trips with `trip_distance = 0` and `total_amount` above `250`;
- trips above `50` miles with high total values;
- trips with implied speeds above `50 mph`;
- trips with tip percentages far above typical behavior.

This output is useful for:

- operational auditing;
- data quality investigations;
- anomalous fare review;
- prioritization of manual review.

## Project structure

- [src/data_pipeline.py](./src/data_pipeline.py): analysis dataset construction
- [src/outlier_analysis.py](./src/outlier_analysis.py): detectors, consensus, and artifact export
- [main.py](./main.py): main execution entry point
- [tests/test_pipeline.py](./tests/test_pipeline.py): automated tests
- [scripts/prepare_dataset.py](./scripts/prepare_dataset.py): dataset preparation from the official parquet

## Run

```bash
cd "nyc-tlc-trip-outliers"
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
curl -L -o data/yellow_tripdata_2024-01.parquet https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet
python3 scripts/prepare_dataset.py
python3 main.py
python3 -m unittest discover -s tests -v
```

## How to adapt it to other contexts

This lab can be adapted to:

- financial transactions
- industrial telemetry
- logistics and supply chain
- hospital operations data
- e-commerce fraud

You mainly need to change:

- the operational signals;
- cleaning thresholds;
- variables fed into the detectors;
- and the manual review criteria.
