# NYC TLC Trip Outliers

## PT-BR

Projeto de detecção de outliers sobre o dataset oficial `NYC TLC Yellow Taxi Trip Records`, usando um volume grande e operacionalmente complexo de corridas urbanas para comparar métodos estatísticos clássicos e técnicas de machine learning não supervisionado.

## Fonte oficial dos dados

- [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- arquivo usado neste projeto: `yellow_tripdata_2024-01.parquet`
- link direto oficial: `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet`

O parquet oficial de janeiro de 2024 contém aproximadamente `2.96 milhões` de corridas. Para tornar o laboratório reproduzível e mais leve localmente, o projeto gera uma amostra tratada de `200.000` registros.

## Objetivo do case

Encontrar corridas anômalas sob diferentes perspectivas:

- estatística univariada;
- comportamento extremo multivariado;
- consenso entre detectores;
- inconsistências operacionais e financeiras.

Exemplos de situações que esse case tenta revelar:

- corridas com `distance = 0` e valor total muito alto;
- velocidades implausíveis;
- gorjetas percentualmente extremas;
- combinações incomuns entre distância, duração e tarifa total.

## Resultado atual

Na configuração atual do projeto:

- `Rows analyzed`: `200.000`
- `IQR outliers`: `31.244`
- `Modified Z-score outliers`: `30.199`
- `Isolation Forest outliers`: `4.000`
- `LOF outliers`: `500`
- `Consensus outliers (3+ methods)`: `4.142`

Leitura rápida:

- métodos estatísticos univariados (`IQR` e `Modified Z-score`) marcam um volume bem maior, porque capturam extremos em variáveis isoladas;
- `Isolation Forest` gera uma visão multivariada mais seletiva;
- `LOF` foi executado sobre uma amostra menor (`25.000` linhas) por custo computacional, focando anomalias locais;
- o grupo com `3+` votos funciona como um recorte mais conservador de corridas realmente suspeitas.

## O que é outlier detection

Outlier detection é o processo de identificar observações que se desviam de forma relevante do comportamento esperado dos dados.

Dependendo do contexto, um outlier pode significar:

- erro de entrada ou medição;
- evento raro, porém válido;
- fraude;
- problema operacional;
- mudança de regime do sistema observado.

Nesse projeto, a ideia não é assumir que todo outlier é “erro”, mas sim produzir sinais úteis para auditoria e investigação.

## Métodos usados

### `IQR`

Método estatístico baseado no intervalo interquartil:

```text
IQR = Q3 - Q1
```

Um valor é marcado como outlier se estiver abaixo de:

```text
Q1 - 1.5 * IQR
```

ou acima de:

```text
Q3 + 1.5 * IQR
```

Ele é simples, interpretável e funciona bem para extremos univariados.

### `Modified Z-score`

Versão robusta do z-score tradicional, baseada na mediana e no `MAD` (`median absolute deviation`):

```text
Modified Z = 0.6745 * (x - median) / MAD
```

É mais resistente a valores extremos do que o z-score baseado em média e desvio padrão.

### `Isolation Forest`

Algoritmo de machine learning não supervisionado que isola observações através de árvores aleatórias.

Intuição:

- pontos “normais” exigem mais divisões para serem isolados;
- pontos raros ou extremos tendem a ser isolados rapidamente;
- quanto menor o caminho médio até o isolamento, maior a chance de anomalia.

### `Local Outlier Factor (LOF)`

Método baseado em densidade local.

Ele compara a densidade de uma observação com a densidade de seus vizinhos:

- se um ponto estiver em uma região muito menos densa que sua vizinhança;
- ele recebe maior score de anomalia.

O `LOF` é útil quando o comportamento “normal” depende muito do contexto local dos dados.

## Por que comparar métodos diferentes

Cada técnica captura um tipo diferente de anomalia:

- `IQR` e `Modified Z-score`: extremos em uma variável por vez
- `Isolation Forest`: anomalias multivariadas globais
- `LOF`: anomalias locais por densidade

Em datasets grandes e confusos, combinar métodos é muito mais informativo do que confiar em um único detector.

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

As features derivadas são importantes porque traduzem regras de negócio implícitas, como:

- velocidade razoável para uma corrida urbana;
- relação entre tarifa e distância;
- relação entre gorjeta e tarifa;
- efeitos de horário e dia da semana.

## Técnicas usadas no projeto

- leitura de `Parquet` oficial
- amostragem reproduzível de grande volume
- limpeza de registros fisicamente impossíveis
- `feature engineering` temporal e operacional
- detecção de outliers com métodos estatísticos
- detecção de anomalias com machine learning não supervisionado
- comparação de contagens e sobreposição entre detectores
- export de exemplos mais extremos para auditoria manual

## Bibliotecas, ferramentas e por que foram usadas

- `pandas`
  Para leitura, transformação e amostragem do dataset.
- `pyarrow`
  Para leitura eficiente do parquet oficial.
- `scikit-learn`
  Para `IsolationForest`, `LocalOutlierFactor` e `RobustScaler`.
- `matplotlib`
  Para gráficos comparativos e dispersão.
- `Python 3`
  Linguagem principal do projeto.
- `curl`
  Para baixar o arquivo oficial da TLC de forma reproduzível.
- `Git / GitHub`
  Para versionamento e apresentação do case.

## Pipeline técnico

1. ler o parquet oficial da TLC;
2. selecionar colunas relevantes para auditoria;
3. calcular duração da corrida;
4. calcular velocidade média e `%` de gorjeta;
5. filtrar registros impossíveis ou extremamente inválidos;
6. gerar amostra reproduzível de `200.000` linhas;
7. aplicar detectores estatísticos univariados;
8. aplicar `Isolation Forest` em variáveis escaladas com `RobustScaler`;
9. aplicar `LOF` em uma amostra menor por custo computacional;
10. contar outliers por método e medir consenso;
11. salvar gráficos e exemplos extremos.

## Visualizações

Contagem de outliers por método:

![Outlier counts](./assets/outlier_counts.png)

Dispersão de `trip_distance` vs `total_amount` com destaque para anomalias do `Isolation Forest`:

![Isolation Forest scatter](./assets/isolation_forest_scatter.png)

Boxplots das variáveis centrais do laboratório:

![Boxplots key variables](./assets/boxplots_key_variables.png)

Leitura rápida dos boxplots:

- `trip_distance`, `trip_duration_minutes` e `total_amount` exibem caudas longas;
- `tip_pct` mostra forte assimetria com poucos valores muito altos;
- esse tipo de visual ajuda a justificar por que métodos robustos e multivariados são importantes além de regras simples.

## Interpretação dos exemplos extremos

Entre os exemplos mais extremos encontrados, apareceram casos como:

- corridas com `trip_distance = 0` e `total_amount` muito alto;
- corridas acima de `50` milhas com valores elevados;
- corridas com velocidade implícita acima de `50 mph`;
- corridas com `%` de gorjeta muito acima do comportamento típico.

Esse tipo de saída é útil para:

- auditoria operacional;
- investigação de qualidade de dados;
- detecção de cobrança anômala;
- revisão manual de corridas suspeitas.

## Estrutura do projeto

- [src/data_pipeline.py](./src/data_pipeline.py): construção da amostra de análise
- [src/outlier_analysis.py](./src/outlier_analysis.py): métodos de detecção e export de artefatos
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

- a definição de sinais operacionais;
- os limites de limpeza;
- as variáveis usadas nos detectores;
- e os critérios de investigação manual.

---

## EN

Outlier detection project built on the official `NYC TLC Yellow Taxi Trip Records` dataset, using a large and operationally complex urban mobility dataset to compare classical statistical methods and unsupervised machine learning techniques.

## Official data source

- [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
- file used in this project: `yellow_tripdata_2024-01.parquet`
- official direct link: `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet`

The official January 2024 parquet contains roughly `2.96 million` trips. To keep the lab reproducible and lighter for local execution, the project builds a cleaned sample of `200,000` records.

## Project goal

Identify anomalous trips from multiple perspectives:

- univariate statistical extremes;
- multivariate extreme behavior;
- detector consensus;
- operational and financial inconsistencies.

Examples of suspicious situations this case tries to reveal:

- trips with `distance = 0` and very high total amount;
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

Quick reading:

- univariate statistical methods (`IQR` and `Modified Z-score`) flag many more records because they capture marginal extremes;
- `Isolation Forest` provides a more selective multivariate view;
- `LOF` was run on a smaller sample (`25,000` rows) because of computational cost, focusing on local anomalies;
- the `3+` vote group acts as a more conservative slice of truly suspicious trips.

## What outlier detection is

Outlier detection is the process of identifying observations that deviate meaningfully from expected behavior in the data.

Depending on the context, an outlier may indicate:

- data entry or measurement error;
- a rare but valid event;
- fraud;
- an operational issue;
- a regime change in the observed system.

In this project, the goal is not to assume every outlier is an “error”, but to produce useful signals for audit and investigation.

## Methods used

### `IQR`

Statistical method based on the interquartile range:

```text
IQR = Q3 - Q1
```

A value is marked as an outlier if it falls below:

```text
Q1 - 1.5 * IQR
```

or above:

```text
Q3 + 1.5 * IQR
```

It is simple, interpretable, and strong for univariate extremes.

### `Modified Z-score`

Robust version of the traditional z-score, based on the median and the `MAD` (`median absolute deviation`):

```text
Modified Z = 0.6745 * (x - median) / MAD
```

It is more resilient to extreme values than the mean/std-based z-score.

### `Isolation Forest`

Unsupervised machine learning algorithm that isolates observations through random trees.

Intuition:

- normal points require more splits to become isolated;
- rare or extreme points tend to be isolated quickly;
- the shorter the average isolation path, the higher the anomaly likelihood.

### `Local Outlier Factor (LOF)`

Density-based method.

It compares the local density of an observation to the density of its neighbors:

- if a point lies in a much less dense region than its neighborhood;
- it gets a higher anomaly score.

`LOF` is especially useful when “normal” behavior depends heavily on local context.

## Why compare different methods

Each technique captures a different kind of anomaly:

- `IQR` and `Modified Z-score`: extremes in one variable at a time
- `Isolation Forest`: global multivariate anomalies
- `LOF`: local density anomalies

On large and messy datasets, combining methods is much more informative than trusting a single detector.

## Signals analyzed

The pipeline works with original and derived variables:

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

Derived features matter because they encode implicit business and operational rules, such as:

- reasonable speed for an urban trip;
- relationship between fare and distance;
- relationship between tip and fare;
- hour-of-day and weekday effects.

## Techniques used in the project

- official `Parquet` ingestion
- reproducible large-scale sampling
- filtering of physically impossible records
- temporal and operational feature engineering
- statistical outlier detection
- unsupervised anomaly detection with machine learning
- comparison of detector counts and overlaps
- export of extreme examples for manual audit

## Libraries, tools, and why they were used

- `pandas`
  For reading, transforming, and sampling the dataset.
- `pyarrow`
  For efficient parquet ingestion.
- `scikit-learn`
  For `IsolationForest`, `LocalOutlierFactor`, and `RobustScaler`.
- `matplotlib`
  For comparative and scatter visualizations.
- `Python 3`
  Main implementation language.
- `curl`
  For reproducible download of the official TLC file.
- `Git / GitHub`
  For versioning and project presentation.

## Technical pipeline

1. read the official TLC parquet;
2. select audit-relevant columns;
3. compute trip duration;
4. compute average speed and tip percentage;
5. filter impossible or extremely invalid records;
6. create a reproducible `200,000`-row sample;
7. apply univariate statistical detectors;
8. apply `Isolation Forest` on `RobustScaler`-scaled variables;
9. apply `LOF` on a smaller sample due to computational cost;
10. count outliers by method and measure consensus;
11. save plots and extreme examples.

## Visualizations

Outlier counts by method:

![Outlier counts](./assets/outlier_counts.png)

Scatter of `trip_distance` vs `total_amount`, highlighting `Isolation Forest` anomalies:

![Isolation Forest scatter](./assets/isolation_forest_scatter.png)

Boxplots for the key variables used in the lab:

![Boxplots key variables](./assets/boxplots_key_variables.png)

Quick reading of the boxplots:

- `trip_distance`, `trip_duration_minutes`, and `total_amount` show long tails;
- `tip_pct` is strongly skewed with a small number of very high values;
- visuals like this help justify why robust and multivariate methods matter beyond simple threshold rules.

## Interpreting the extreme examples

Among the most extreme examples found, the project surfaced cases such as:

- trips with `trip_distance = 0` and very high `total_amount`;
- trips above `50` miles with high total value;
- trips with implied speed above `50 mph`;
- trips with unusually high tip percentages.

This kind of output is useful for:

- operational auditing;
- data quality investigations;
- anomalous fare review;
- manual review of suspicious trips.

## Project structure

- [src/data_pipeline.py](./src/data_pipeline.py): analysis dataset construction
- [src/outlier_analysis.py](./src/outlier_analysis.py): detection methods and artifact export
- [main.py](./main.py): main execution entry point
- [tests/test_pipeline.py](./tests/test_pipeline.py): automated tests
- [scripts/prepare_dataset.py](./scripts/prepare_dataset.py): prepare the analysis dataset from the official parquet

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
- and the manual investigation criteria.
