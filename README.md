# Predição de Diabetes com Métodos de Ensemble: Bagging × Boosting

Comparação de algoritmos de *ensemble* (bagging e boosting) na classificação de pré-diabetes e diabetes a partir de indicadores de saúde autorrelatados, usando o BRFSS 2015 do CDC. Trabalho desenvolvido para a disciplina **Redes Neurais** (IFMA, Campus Caxias).

> **Aviso:** projeto acadêmico. Os modelos estimam risco a partir de respostas de questionário e **não** constituem ferramenta de diagnóstico clínico.

## Objetivo

Verificar se métodos de ensemble superam modelos simples em um problema real com classes desbalanceadas, e comparar as duas estratégias sob as mesmas condições de dados, de tratamento do desbalanceamento e de avaliação, considerando também o custo computacional.

## Dados

- **Fonte:** [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) (Kaggle), derivado do BRFSS 2015 do CDC.
- **Arquivo usado:** `diabetes_binary_health_indicators_BRFSS2015.csv` (versão binária **desbalanceada**).
- **Tamanho original:** 253.680 respostas, 21 atributos e o alvo `Diabetes_binary` (0 = sem diabetes; 1 = pré-diabetes ou diabetes).
- **Pré-processamento:** remoção de 24.206 linhas duplicadas antes da divisão (restam 229.474 linhas, com 15,3% de casos positivos) e padronização dos 7 atributos não binários apenas na regressão logística, dentro de um `Pipeline`.
- **Divisão:** 70% treino e 30% teste, estratificada, `random_state=42`.

## Modelos avaliados

| Grupo | Modelos |
|---|---|
| *Baselines* | Dummy (classe mais frequente), árvore de decisão (profundidade 6), regressão logística |
| *Bagging* | `BaggingClassifier` (árvores), `RandomForestClassifier`, `ExtraTreesClassifier` |
| *Boosting* | `AdaBoostClassifier`, `XGBClassifier`, `LGBMClassifier` |

<!-- O desbalanceamento é tratado com ponderação de classes (`class_weight` e `scale_pos_weight`), sem reamostragem. Não houve ajuste de hiperparâmetros. -->

## Avaliação

- Métricas no teste: AUC-ROC, AUC-PR, precisão, recall e F1 da classe positiva, AUC-ROC de treino (indicador de sobreajuste) e tempos de treino e predição.
- Validação cruzada estratificada (3 partições) sobre o treino, para seis modelos.
- Importância dos atributos (Random Forest, Extra Trees, XGBoost e LightGBM), matrizes de confusão e curvas ROC e precisão-recall.

<!-- ## Principais resultados

Conjunto de teste, ordenado por AUC-PR:

| Modelo | Grupo | AUC-ROC | AUC-PR |
|---|---|---|---|
| LightGBM | Boosting | 0,818 | 0,442 |
| XGBoost | Boosting | 0,817 | 0,439 |
| Regressão logística | Baseline | 0,810 | 0,410 |
| Árvore simples | Baseline | 0,797 | 0,396 |
| Random Forest | Bagging | 0,782 | 0,361 |
| Bagging (árvores) | Bagging | 0,764 | 0,337 |
| Extra Trees | Bagging | 0,755 | 0,319 |
| AdaBoost | Boosting | 0,693 | 0,258 |
| Dummy | Baseline | 0,500 | 0,153 |

Principais conclusões:

- LightGBM e XGBoost ficaram no topo, sem diferença consistente entre si, mas com ganho pequeno sobre a regressão logística.
- Os três modelos de bagging sobreajustaram (AUC-ROC de treino igual a 1,000) e ficaram abaixo dos baselines de árvore simples e regressão logística.
- O AdaBoost, na configuração usada, subajustou.
- Recall e F1 com limiar 0,5 não são comparáveis entre as famílias; AUC-ROC e AUC-PR são os critérios mais adequados.

## Como executar

**No Google Colab (como foi desenvolvido):** envie o CSV ao Google Drive, abra o notebook e ajuste o caminho na célula de carregamento (`pd.read_csv(...)`). Depois execute as células **na ordem**, pois a célula de preparação reinicia as listas de resultados.

**Localmente:**

```bash
pip install pandas numpy scikit-learn xgboost lightgbm matplotlib jupyter
jupyter notebook diabetes_predictor.ipynb
```

No uso local, remova as células de `google.colab` e `drive.mount` e aponte `pd.read_csv` para `data/diabetes_binary_health_indicators_BRFSS2015.csv`. A célula de validação cruzada e o treino dos modelos de bagging são as etapas mais demoradas. -->

