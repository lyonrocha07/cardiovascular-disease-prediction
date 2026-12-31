import streamlit as st
from src.predict import CardiovascularPredictor

# Configuração da página
st.set_page_config(
    page_title="Triagem Cardiovascular Inteligente",
    page_icon="🫀",
    layout="wide"
)

# Carrega o modelo treinado em cache para resposta instantânea
@st.cache_resource
def load_predictor():
    return CardiovascularPredictor(model_path="models/cardio_pipeline_v1.joblib")

predictor = load_predictor()

# Cabeçalho Executivo
st.title("🫀 Sistema Inteligente de Triagem Cardiovascular")
st.markdown(
    """
    **Ferramenta de apoio à decisão clínica baseada em Machine Learning (LightGBM).**  
    Preencha os indicadores básicos de triagem do paciente abaixo para estimar a probabilidade de presença de doença cardiovascular e orientar o acompanhamento preventivo.
    """
)
st.divider()

# Formulário em duas colunas para entrada limpa dos dados
col1, col2 = st.columns(2)

with col1:
    st.subheader("📋 Dados Antropométricos e Hábitos")
    age = st.slider("Idade (anos)", min_value=25, max_value=80, value=50)
    height = st.number_input("Altura (cm)", min_value=130, max_value=220, value=168)
    weight = st.number_input("Peso (kg)", min_value=35.0, max_value=200.0, value=75.0, step=0.5)
    active_label = st.radio(
        "Pratica atividade física regularmente?",
        options=["Sim (Ativo)", "Não (Sedentário)"],
        horizontal=True
    )
    active = 1 if active_label == "Sim (Ativo)" else 0

with col2:
    st.subheader("🩺 Exames Clínicos e Pressão Arterial")
    ap_hi = st.number_input("Pressão Sistólica — Máxima (mmHg)", min_value=80, max_value=250, value=120)
    ap_lo = st.number_input("Pressão Diastólica — Mínima (mmHg)", min_value=40, max_value=180, value=80)

    chol_map = {"Normal": 1, "Acima do Normal": 2, "Muito Alto": 3}
    chol_label = st.selectbox("Nível de Colesterol", options=list(chol_map.keys()))
    cholesterol = chol_map[chol_label]

    gluc_map = {"Normal": 1, "Acima do Normal": 2, "Muito Alta": 3}
    gluc_label = st.selectbox("Nível de Glicose", options=list(gluc_map.keys()))
    gluc = gluc_map[gluc_label]

st.divider()

# Botão de Predição e Validação Clínica
if st.button("🔍 Avaliar Risco Cardiovascular", type="primary", use_container_width=True):
    if ap_hi <= ap_lo:
        st.error("⚠️ Erro de medição: A pressão sistólica (máxima) deve ser estritamente maior que a pressão diastólica (mínima). Por favor, verifique os valores.")
    else:
        patient_input = {
            'age': age,
            'height': height,
            'weight': weight,
            'ap_hi': ap_hi,
            'ap_lo': ap_lo,
            'cholesterol': cholesterol,
            'gluc': gluc,
            'active': active
        }

        resultado = predictor.predict_patient(patient_input)
        prob_pct = resultado['probability'] * 100
        th_pct = resultado['threshold'] * 100

        st.subheader("📊 Resultado da Triagem")

        # Cartões de métricas clínicas calculadas automaticamente
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Probabilidade Estimada", f"{prob_pct:.1f}%")
        m2.metric("IMC Calculado", f"{resultado['bmi']:.1f} kg/m²")
        m3.metric("Pressão Arterial Média", f"{resultado['map_pressure']:.1f} mmHg")

        bp_traducao = {
            'normal': 'Normal',
            'elevated': 'Elevada',
            'hypertension_1': 'Hipertensão Estágio 1',
            'hypertension_2': 'Hipertensão Estágio 2'
        }
        m4.metric("Classificação Pressórica", bp_traducao.get(resultado['bp_category'], resultado['bp_category']))

        # Alerta visual baseado no threshold calibrado do modelo (44.25%)
        if resultado['high_risk']:
            st.error(
                f"🚨 **ALTO RISCO CARDIOVASCULAR DETECTADO ({prob_pct:.1f}% >= limiar clínico de {th_pct:.1f}%)**\n\n"
                "Recomendação: Encaminhar o paciente para avaliação cardiológica completa e acompanhamento preventivo prioritário."
            )
        else:
            st.success(
                f"✅ **BAIXO RISCO CARDIOVASCULAR ({prob_pct:.1f}% < limiar clínico de {th_pct:.1f}%)**\n\n"
                "Recomendação: Manter hábitos saudáveis e monitoramento preventivo de rotina."
            )

# Rodapé com aviso médico e contexto do projeto
st.caption(
    "Aviso: Este aplicativo é um projeto demonstrativo de Ciência de Dados (metodologia CRISP-DM) e não substitui diagnóstico ou orientação médica profissional."
)
