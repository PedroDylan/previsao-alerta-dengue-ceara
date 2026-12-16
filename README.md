# Previsão do nível de alerta de dengue no Ceará

Projeto da disciplina de Aprendizagem de Máquina (IFCE, campus Maracanaú), Modalidade 1: projeto com dados públicos.
Dupla: Pedro Dylan e Licia Barreto.

## A pergunta

O histórico recente de casos, a transmissibilidade (Rt) e o clima de um município cearense permitem prever, com 1, 2 e 4 semanas de antecedência, o nível de alerta de dengue publicado pelo InfoDengue (1 verde, 2 amarelo, 3 laranja, 4 vermelho)?

É um problema de classificação multiclasse e ordinal sobre série temporal. Chamamos de alerta os níveis 3 e 4.

## Dados

- Fonte: API `alertcity` do InfoDengue (notificações do SINAN, clima da REDEMET e população do IBGE). A lista de municípios vem da API de localidades do IBGE.
- 184 municípios do Ceará, de 2015 a 2025, com 574 semanas epidemiológicas cada: 105.616 linhas.
- Desbalanceamento forte: nível 1 em 86,5% das semanas, nível 2 em 9,3%, nível 4 em 3,8% e nível 3 em apenas 0,46% (488 semanas).
- Os dados baixados são a versão revisada do InfoDengue, e não o que estaria disponível em tempo real. Por isso as últimas 8 semanas da série foram descartadas.

Os arquivos brutos não estão no repositório (cerca de 22 MB). O notebook baixa tudo da API na primeira execução e guarda em cache.

## Método

- Alvo no futuro: o nível em t + k, com k = 1, 2 e 4, calculado dentro de cada município (`groupby` + `shift(-k)`). Os atributos usam só informação até a semana t.
- 36 atributos: variáveis de entrada, defasagens de 1 a 4 semanas, médias móveis de 4 semanas e seno e cosseno da semana do ano.
- Divisão temporal, sem embaralhar: treino até 31/12/2021, validação em 2022 e 2023, teste em 2024 e 2025. Nas fronteiras há purga: uma linha só entra em um conjunto se a semana do alvo também cai nele.
- Modelos: persistência (repete o nível de hoje), regressão logística, Random Forest e LightGBM, com pesos de classe balanceados.
- Hiperparâmetros por `RandomizedSearchCV` (10 sorteios, otimizando o macro-F1) com `TimeSeriesSplit` e intervalo entre treino e validação. O modelo é escolhido pela validação, retreinado em treino mais validação e avaliado uma única vez no teste, com 3 sementes.
- Dois alvos: o nível em quatro classes e o alerta sim ou não.
- Métrica principal: macro-F1, porque a acurácia engana com 86% das semanas em nível 1. Também medimos recall e precisão do alerta e o erro ordinal.

## Resultados

Macro-F1 no teste (2024 e 2025). Em negrito, o modelo escolhido pela validação em cada horizonte.

| Modelo | k = 1 | k = 2 | k = 4 |
| --- | --- | --- | --- |
| Persistência | 0,712 | 0,588 | 0,494 |
| Regressão logística | 0,671 | 0,518 | 0,423 |
| Random Forest | **0,750** | 0,625 | **0,507** |
| LightGBM | 0,737 | **0,603** | 0,489 |

![Métricas por horizonte](figuras/03_metricas_por_horizonte_multiclasse.png)

O que encontramos:

- Com 1 semana de antecedência o Random Forest supera a persistência (0,750 contra 0,712) e detecta mais alertas: recall de 0,947 contra 0,742, ao custo de uma precisão menor (0,583 contra 0,739).
- Com 2 e 4 semanas o ganho sobre a persistência é pequeno (0,015 e 0,013 com os modelos escolhidos) e não está demonstrado. Por ano, o modelo escolhido vence em 2024 e perde em 2025 nesses horizontes.
- O nível 3 quase não é previsto a partir de k = 2: acerto de 0,88, 0,11 e 0,10 em k = 1, 2 e 4. O teste tem só 83 semanas desse nível.
- O alvo binário (alerta sim ou não) não ajudou: a persistência tem o maior macro-F1 nos três horizontes (0,866, 0,784 e 0,712).
- Desvio entre sementes de no máximo 0,005.

![Matrizes de confusão](figuras/04_matrizes_confusao_multiclasse.png)

### O `p_rt1` e a circularidade

O `p_rt1` entra no cálculo do próprio alerta do InfoDengue, então o modelo poderia estar só reproduzindo a regra. Para medir isso, refizemos o experimento sem ele e sem os níveis passados (macro-F1 em k = 1, Random Forest):

| Variante | Macro-F1 |
| --- | --- |
| Completo | 0,751 |
| Sem `p_rt1` | 0,747 |
| Sem níveis passados | 0,723 |
| Sem `p_rt1` e sem níveis passados | 0,724 |
| Só clima, sazonalidade e população | 0,414 |

Tirar o `p_rt1` custa no máximo 0,006 de macro-F1 entre os horizontes. Mesmo sem ele e sem os níveis passados, o modelo de k = 1 fica acima da persistência. A informação útil está nos casos, na incidência e no Rt. O clima sozinho não basta.

![Ablação do p_rt1](figuras/06_ablacao_p_rt1.png)

Pela importância por permutação (k = 1), as variáveis que mais pesam são `nivel_atual` (queda de 0,133 no macro-F1) e `p_rt1` (0,091), seguidas de casos, casos estimados, incidência e umidade máxima.

![Importância das variáveis](figuras/07_importancia.png)

## Limitações

- O teste tem poucos alertas: 3,3% das semanas, contra 4,5% no treino. São só dois anos, e não estimamos intervalo de confiança.
- O alvo vem das regras do próprio InfoDengue, e os dados são revisados.
- Em 16 das 18 escolhas de hiperparâmetros, algum valor ficou na borda da grade. A busca ainda precisa ser ampliada.
- Ficaram de fora a validação ano a ano, o LSTM e as variáveis do IBGE.
- O perfil completo levou cerca de 127 minutos, dos quais 88 de experimentos.

## Como executar

```
pip install -r requirements.txt
python projeto_dengue_ceara.py
```

O mesmo código está em `projeto_dengue_ceara.ipynb` e roda no Google Colab ou no Jupyter. Os parâmetros ficam na Seção 0. A variável `PERFIL` controla o tamanho do experimento:

| Perfil | Uso | Municípios | Combinações por busca | Sementes |
| --- | --- | --- | --- | --- |
| `teste` | conferir se tudo funciona, em poucos minutos | 20 | 2 | 2 |
| `rapido` | resultados parciais | todos | 4 | 2 |
| `completo` | resultados finais | todos | 10 | 3 |

Tudo o que o código produz é salvo na pasta `projeto_dengue_ce/`: tabelas em `resultados/`, figuras em `figuras/` e um `saidas_projeto.zip` com os dois conjuntos. Com `USAR_DRIVE = True`, o cache e os resultados ficam no Google Drive.

## Conteúdo do repositório

- `projeto_dengue_ceara.ipynb` e `projeto_dengue_ceara.py`: o pipeline completo, do download à ablação. O `.py` é o mesmo código em formato de script.
- `figuras/`: gráficos gerados na execução completa.
- `resultados/`: tabelas em CSV, o log da execução (`log_execucao.txt`) e o manifesto do download.
- `requirements.txt`: pacotes usados.

## Autores

- Pedro Dylan ([@PedroDylan](https://github.com/PedroDylan))
- Licia Barreto ([@LiciaBarreto23](https://github.com/LiciaBarreto23))
