# Detecção de Fraude em Cartão de Crédito com Python, XGBoost e SHAP

Projeto completo de Ciência de Dados aplicada a serviços financeiros para **detectar fraudes em transações reais de cartão de crédito** — um cenário de desbalanceamento extremo no qual **apenas 0,17% das transações são fraudulentas** e a acurácia convencional engana completamente.

Todo o fluxo está organizado em **cinco passos reproduzíveis** em um único notebook ([`notebooks/deteccao_fraude_cartao_credito.ipynb`](notebooks/deteccao_fraude_cartao_credito.ipynb)), com o dataset público carregado diretamente pelo link oficial, sem necessidade de downloads manuais.

---

## Por que a Acurácia Engana?

No dataset público original (**284.807 transações**, sendo apenas **492 fraudes — 0,1727%**), um classificador trivial (`DummyClassifier`) que prevê *"transação legítima"* para 100% dos casos atinge:

- **Acurácia**: `99,83%`
- **Recall da fraude**: `0,00%` *(deixa passar todas as 492 fraudes)*
- **Precision da fraude**: `0,00%`

Por isso, a escolha das métricas é o eixo central deste projeto:

| Métrica | Papel no Projeto | Justificativa |
| :--- | :--- | :--- |
| **Recall da Fraude** *(Sensibilidade)* | **Métrica primária** | Mede a proporção de fraudes reais capturadas (`TP / (TP + FN)`). Cada Falso Negativo representa prejuízo financeiro direto. |
| **Precision da Fraude** | **Métrica de controle operacional** | Mede quantos alertas disparados são realmente fraude (`TP / (TP + FP)`), evitando bloqueios indevidos de clientes legítimos e sobrecarga da equipe antifraude. |
| **PR-AUC** *(Average Precision)* | **Critério de seleção do modelo** | Avalia o ranqueamento em todos os limiares sem sofrer inflação pelos ~284 mil Verdadeiros Negativos (ao contrário da ROC-AUC). |
| **F2-Score & Custo Financeiro** | **Critério de ajuste de limiar** | O `F2-Score` atribui peso **2× maior ao Recall**; cruzado com uma simulação de custo financeiro real em euros (`Amount`), ancora o limiar em impacto de negócio. |

![Exploração das Classes](assets/01_exploracao_classes.png)

---

## Estrutura do Projeto em 5 Passos

1. **Carregamento pelo Link Público, Exploração e o Paradoxo da Acurácia**: leitura direta via `pd.read_csv` de `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`, diagnóstico de nulos/duplicatas, demonstração prática do paradoxo da acurácia e análise de `Amount` e `Time`.
2. **Preparação dos Dados sem Vazamento (*Data Leakage*)**:
   - Remoção de **1.081 duplicatas exatas** (1.062 legítimas e 19 fraudes) antes da divisão, impedindo que transações idênticas apareçam simultaneamente no treino e na avaliação.
   - Divisão estratificada em **Treino (60% — 170.235)**, **Validação (20% — 56.745)** e **Teste (20% — 56.746)**.
   - Escalonamento apenas de `Time` e `Amount` com `RobustScaler` (resiliente a *outliers* em `Amount`) ajustado **exclusivamente no treino**.
3. **Treinamento e Comparação de Modelos pelo Recall da Fraude**:
   - Comparação entre **Regressão Logística**, **Random Forest** e **XGBoost** usando ponderação de classes sensível ao custo em vez de *oversampling* sintético (preservando a distribuição real no espaço PCA).
   - No XGBoost, aplicou-se ponderação amortecida `scale_pos_weight = sqrt(n_legit / n_fraud) ≈ 24,46` para evitar instabilidade nos gradientes sob razão 598:1, maximizando o PR-AUC e preservando boa separação probabilística para o Passo 4.
4. **Ajuste do Limiar de Decisão (*Threshold Tuning*) e Avaliação Final no Teste**:
   - Otimização do ponto de corte **exclusivamente na Validação**, cruzando **F2-Score** e **custo financeiro esperado** (prejuízo das fraudes perdidas com piso de €25 + custo operacional de €10 por alerta falso).
   - Avaliação única e imparcial no conjunto de **Teste** (dados nunca vistos).
5. **Explicabilidade do Modelo com SHAP**:
   - Explicação global (*Bar Plot* e *Beeswarm* com `shap.TreeExplainer`) e local (estudo de caso de um **Verdadeiro Positivo** e de um **Falso Negativo** no conjunto de teste).

---

## Principais Resultados

### 1. Comparação de Modelos na Validação (Limiar Padrão = `0,50`)

| Modelo | Recall (Fraude) | Precision (Fraude) | F1-Score | F2-Score | PR-AUC | ROC-AUC | Acurácia | FP (Alertas Falsos) | Tempo Treino |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** *(selecionado)* | 75,53% | **89,87%** | 0,8208 | 0,7802 | **0,7964** | **0,9728** | 99,95% | **8** | 2,17 s |
| **Random Forest** | 77,66% | 89,02% | **0,8295** | **0,7969** | 0,7852 | 0,9472 | 99,95% | 9 | 26,49 s |
| **Regressão Logística** | **85,11%** | 5,87% | 0,1097 | 0,2299 | 0,6926 | 0,9712 | 97,71% | 1.284 | 2,15 s |
| **Baseline Dummy** | 0,00% | 0,00% | 0,0000 | 0,0000 | 0,0017 | 0,5000 | 99,83% | 0 | 0,01 s |

**Por que o XGBoost foi escolhido?**
- A **Regressão Logística** atinge 85,11% de Recall, mas dispara **1.284 falsos alarmes** (Precision de apenas 5,87%), inviável operacionalmente.
- O **XGBoost** entrega o maior **PR-AUC (0,7964)** e o maior **ROC-AUC (0,9728)**, treinando **12× mais rápido** que o Random Forest — o melhor ranqueamento global para otimizar o limiar na etapa seguinte.

![Comparação de Modelos](assets/02_comparacao_modelos.png)

---

### 2. Ajuste do Limiar de Decisão e Avaliação Final no Conjunto de Teste

Na validação, tanto o **máximo F2-Score** quanto o **menor custo financeiro estimado** convergiram exatamente para o limiar **`0,29`** (`0,292`).

![Ajuste do Limiar de Decisão](assets/03_ajuste_limiar.png)

Aplicando esse limiar congelado uma única vez no conjunto de **Teste (56.746 transações inéditas, 95 fraudes)**:

| Cenário (Conjunto de Teste — XGBoost) | Recall (Fraude) | Precision (Fraude) | F1-Score | F2-Score | Fraudes Detectadas (TP) | Fraudes Perdidas (FN) | Alertas Falsos (FP) | Fraudes Evitadas (€) | Custo Total Estimado (€) | Alertas / 10k Transações |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Limiar Padrão (`0,50`) | 80,00% | 96,20% | 0,8736 | 0,8279 | 76 / 95 | 19 | 3 | € 10.297,29 | € 2.962,10 | 13,9 |
| **Limiar Ajustado (`0,29`)** | **84,21%** | **94,12%** | **0,8889** | **0,8602** | **80 / 95** | **15** | **5** | **€ 10.508,38** | **€ 2.727,44** | **15,0** |

- O ajuste de limiar elevou o **Recall da fraude em +4,21 p.p.** (capturando **4 fraudes adicionais** no teste) ao custo de apenas **2 falsos alarmes extras** em 56.651 transações legítimas, mantendo **94,12% de Precision** e reduzindo o custo total estimado em **7,9%**.
- O **PR-AUC no conjunto de teste** alcançou **`0,8694`**.

![Avaliação Final no Teste](assets/04_avaliacao_final_teste.png)

---

### 3. Explicabilidade com SHAP (Global e Local)

- **Visão Global**: os componentes **`V14`**, **`V4`**, **`V12`**, **`V10`** e **`V3`** concentram o maior poder discriminativo do XGBoost, com **`Amount`** figurando entre as 12 variáveis mais relevantes. Valores fortemente negativos em `V14`, `V12` e `V10` e valores elevados em `V4` elevam acentuadamente a log-chance de fraude.

![SHAP Global](assets/05_shap_global.png)

- **Visão Local**:
  - **Verdadeiro Positivo (fraude de € 1.354,25, probabilidade 99,86%)**: disparada principalmente por `V14 = -4,86`, `V12 = -3,70`, `V10 = -4,32`, `V17 = -4,19` e `V4 = 3,29`.
  - **Falso Negativo (fraude de € 2,22, probabilidade 6,97%)**: embora `V14 = -4,94` e `V4 = 4,51` tenham sinalizado risco elevado, o comportamento atipicamente normal em `V7`, `V10`, `V1`, `V16` e `V12` derrubou o *score* final — um indício claro de como transações de teste de cartão de baixo valor podem se beneficiar de uma faixa intermediária de desafio (*2FA/SMS*).

![SHAP Local](assets/06_shap_local_casos.png)

---

## Estrutura de Arquivos

```text
credit-card-fraud-detection/
├── assets/
│   ├── 01_exploracao_classes.png
│   ├── 02_comparacao_modelos.png
│   ├── 03_ajuste_limiar.png
│   ├── 04_avaliacao_final_teste.png
│   ├── 05_shap_global.png
│   └── 06_shap_local_casos.png
├── notebooks/
│   └── deteccao_fraude_cartao_credito.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Como Reproduzir Localmente

```bash
# 1. Clone o repositório e acesse a pasta
cd credit-card-fraud-detection

# 2. Crie e ative um ambiente virtual
python3 -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Abra e execute o notebook (o dataset é baixado automaticamente pelo link público)
jupyter notebook notebooks/deteccao_fraude_cartao_credito.ipynb
```

---

## Créditos do Dataset

- Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson e Gianluca Bontempi (2015). *Calibrating Probability with Undersampling for Unbalanced Classification*. Machine Learning Group — ULB.
- Espelho público direto utilizado no notebook: `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`.
