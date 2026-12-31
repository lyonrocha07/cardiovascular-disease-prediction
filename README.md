# 🫀 Detecção Precoce de Doenças Cardiovasculares (CRISP-DM)

> **Sistema preditivo de triagem clínica baseado em Machine Learning (LightGBM) para identificar precocemente pacientes com risco cardiovascular, direcionando-os para acompanhamento preventivo e evitando custos elevados com internações de emergência.**

---

## 📌 1. Problema e Contexto de Negócio

As doenças cardiovasculares estão entre as principais causas de internação de emergência e óbito no mundo. Para **operadoras de planos de saúde** e **redes de medicina preventiva**, a descoberta tardia dessas condições gera um forte impacto financeiro:

* **Sem triagem preditiva (Descoberta tardia):** Pacientes assintomáticos evoluem para crises graves (infarto, AVC, insuficiência cardíaca), exigindo remoção de emergência, cirurgias e diárias em UTI — onde um único dia de internação pode custar mais do que anos de acompanhamento ambulatorial.
* **Com triagem preditiva (Prevenção direcionada):** Ao analisar indicadores simples coletados na triagem clínica (idade, pressão arterial, peso, altura, colesterol, glicose e atividade física), o algoritmo sinaliza pacientes de alto risco antes do agravamento, permitindo intervenções preventivas de baixo custo.

### 🎯 Objetivo do Projeto
Desenvolver um modelo de classificação binária capaz de detectar pelo menos **75% dos pacientes com doença cardiovascular (`Recall >= 75%`)** na triagem, maximizando a precisão dos alertas e o retorno financeiro sobre o investimento (**ROI**).

---

## 📊 2. Visão Geral dos Dados

A base de dados conta com **70.000 registros clínicos** e **11 variáveis explicativas**, perfeitamente balanceada entre pacientes saudáveis (`50,03%`) e diagnosticados com doença cardiovascular (`49,97%`).

* **Dados Demográficos e Antropométricos:** Idade, gênero, altura (`cm`) e peso (`kg`).
* **Exames Clínicos:** Pressão arterial sistólica (`ap_hi`), pressão arterial diastólica (`ap_lo`), nível de colesterol (`1, 2, 3`) e nível de glicose (`1, 2, 3`).
* **Hábitos de Vida:** Tabagismo (`smoke`), consumo de álcool (`alco`) e prática de atividade física (`active`).

---

## 🛠️ 3. Metodologia (CRISP-DM)

O projeto foi conduzido seguindo rigorosamente todas as etapas do ciclo **CRISP-DM**, com isolamento total do conjunto de teste (`20%` estratificado) desde o início para prevenir qualquer vazamento de dados (*data leakage*):

1. **Saneamento e Qualidade dos Dados:**
   * Conversão da idade de dias para anos inteiros.
   * Remoção de registros com erros fisiológicos impossíveis de digitação (pressões negativas, sistólica menor ou igual à diastólica, alturas abaixo de `130 cm` ou pesos abaixo de `35 kg`), preservando mais de `97,5%` dos registros válidos.
2. **Engenharia de Atributos Clínicos (*Feature Engineering*):**
   * `bmi` e `bmi_category`: Índice de Massa Corporal e classificação clínica da OMS.
   * `pulse_pressure`: Pressão de pulso (`ap_hi - ap_lo`), indicador de rigidez arterial.
   * `map_pressure`: Pressão Arterial Média (`(ap_hi + 2 * ap_lo) / 3`).
   * `bp_category`: Classificação clínica de hipertensão conforme diretrizes médicas.
   * `metabolic_risk_score` e `lifestyle_risk_score`: Índices compostos de risco metabólico e hábitos.
3. **Análise Exploratória e Diagnóstico Estatístico (EDA):**
   * Avaliação quantitativa do poder discriminativo individual via **Teste KS**, **Coeficiente de Overlap (KDE)**, **Qui-Quadrado**, **V de Cramér** e **AUC-ROC univariado**.
   * **Principais Insights:** A pressão arterial (`ap_hi`, `map_pressure`, `bp_category`), a idade e o nível de colesterol demonstraram ser os fatores mais fortemente associados à presença de doença cardiovascular; o gênero isoladamente não apresentou diferença estatística relevante (`~49,5%` de prevalência em ambos os sexos).
4. **Seleção de Atributos (*Filter Method + Boruta*):**
   * Combinação de filtros estatísticos com o algoritmo *Wrapper* **Boruta**, mantendo **14 variáveis relevantes** e descartando atributos sem poder preditivo (`gender`, `smoke`, `alco`, `lifestyle_risk_score` e a redundância `age_group`).
5. **Preparação para Modelagem:**
   * Testes de normalidade (*Shapiro-Wilk* e *Kolmogorov-Smirnov*) e diagnóstico de *outliers* via IQR guiaram o uso de **`RobustScaler`** para variáveis com cauda longa (`ap_lo`, `weight`, `bmi`, `pulse_pressure`, `map_pressure`, `metabolic_risk_score`) e **`MinMaxScaler`** para variáveis de baixa dispersão extrema (`age`, `height`, `ap_hi`).
   * Aplicação de **`OneHotEncoder`** nas variáveis categóricas e ordinais médicas.
6. **Modelagem, Otimização e Calibração de Threshold:**
   * Comparação entre *Baseline Aleatório*, *Logistic Regression*, *Random Forest*, *LightGBM* e *XGBoost*.
   * Ajuste fino de hiperparâmetros via **Random Search** e **Bayesian Search (Optuna)** com validação cruzada estratificada (`5-Fold`).
   * Calibração do limiar de decisão (*threshold*) na curva *Precision-Recall* para **`0.4425`**, atingindo a meta clínica de `75%` de *Recall*.

---

## 🏆 4. Resultados Técnicos (Conjunto Inédito de Teste)

O modelo campeão **LightGBM (Otimizado via Optuna + Threshold Calibrado em `0.4425`)** demonstrou alta estabilidade entre treino, validação e teste final:

| Métrica | Validação (`th=0.4425`) | Teste Final (`th=0.4425`) |
| :--- | :---: | :---: |
| **ROC-AUC** | `0.8062` | **`0.7977`** |
| **Recall (Sensibilidade)** | `75.00%` | **`74.63%`** |
| **Precision** | `72.50%` | **`71.39%`** |
| **F1-Score** | `0.7373` | **`0.7297`** |
| **Accuracy** | `73.55%` | **`72.67%`** |

---

## 💰 5. Impacto Financeiro e Simulação de ROI

Para traduzir as métricas técnicas em valor para o negócio, foi estruturada uma simulação financeira considerando:
* **Economia média evitada por internação de emergência prevenida:** `US$ 2.105,65` (ponderada por faixa de risco clínico entre `US$ 1.500` e `US$ 4.000`).
* **Taxa de adesão dos pacientes alertados ao programa preventivo:** `40%`.
* **Custos operacionais considerados:** Desenvolvimento (`US$ 20.000`), manutenção anual (`US$ 4.000`), triagem inicial de todos os pacientes alertados (`US$ 50/paciente`, incluindo falsos positivos) e acompanhamento preventivo efetivo (`US$ 300/paciente aderente`).

| Cenário | Threshold | Recall | Precision | Pacientes Alertados | Emergências Evitadas | Economia Líquida Anual | ROI Anual |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Calibrado (Meta Clínica)** | `0.4425` | `74.63%` | `71.39%` | `36.566` | `10.442` | **`US$ 17.002.287,94`** | **`3.41x`** |
| **Padrão** | `0.5000` | `67.48%` | `75.15%` | `31.404` | `9.441` | `US$ 15.451.840,00` | `3.50x` |

---

## 🗂️ 6. Estrutura do Repositório

```text
projeto-cardiovascular/
├── data/
│   └── raw/                         # Base de dados original (cardio_train.csv)
├── models/
│   └── cardio_pipeline_v1.joblib    # Pipeline serializado (modelo, scalers, encoder e threshold)
├── notebooks/
│   └── 01_projeto_cardiovascular_crispdm.ipynb  # Notebook completo com EDA, testes e modelagem
├── src/
│   ├── __init__.py
│   ├── features.py                  # Limpeza fisiológica e engenharia de atributos clínicos
│   ├── train.py                     # Script modular de treinamento e exportação do pipeline
│   └── predict.py                   # Classe de inferência para novos pacientes em produção
├── app.py                           # Aplicação web interativa desenvolvida em Streamlit
├── requirements.txt                 # Dependências exatas do ambiente
└── README.md                        # Documentação executiva do projeto
```

---

## 🚀 7. Como Executar Localmente

1. **Clone o repositório:**
   ```bash
   git clone https://github.com
   cd projeto-cardiovascular
   ```

2. **Crie e ative um ambiente virtual e instale as dependências:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # No Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Execute o treinamento modular (opcional — o modelo já está salvo em `models/`):**
   ```bash
   python -m src.train
   ```

4. **Inicie a aplicação web interativa (Streamlit):**
   ```bash
   streamlit run app.py
   ```

---

## 👤 Autor

Desenvolvido por **Lyon** — Cientista de Dados em formação com foco em soluções orientadas a impacto de negócio.
* 🔗 **Portfólio:** [Adicione o link da sua página no GitHub Pages]
* 💼 **LinkedIn:** [Adicione o link do seu LinkedIn]
