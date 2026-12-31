import numpy as np
import pandas as pd

CLEANING_RULES = {
    'ap_hi_min': 80,
    'ap_hi_max': 250,
    'ap_lo_min': 40,
    'ap_lo_max': 180,
    'height_min': 130,
    'height_max': 220,
    'weight_min': 35,
    'weight_max': 200
}

def clean_medical_data(df: pd.DataFrame, age_in_days: bool = True) -> pd.DataFrame:
    """Remove registros com erros fisiológicos impossíveis e converte idade se necessário."""
    df_clean = df.copy()

    if 'id' in df_clean.columns:
        df_clean = df_clean.drop(columns=['id'])

    if age_in_days:
        df_clean['age'] = (df_clean['age'] / 365.25).astype(int)

    valid_mask = (
        (df_clean['ap_hi'] >= CLEANING_RULES['ap_hi_min']) & (df_clean['ap_hi'] <= CLEANING_RULES['ap_hi_max']) &
        (df_clean['ap_lo'] >= CLEANING_RULES['ap_lo_min']) & (df_clean['ap_lo'] <= CLEANING_RULES['ap_lo_max']) &
        (df_clean['ap_hi'] > df_clean['ap_lo']) &
        (df_clean['height'] >= CLEANING_RULES['height_min']) & (df_clean['height'] <= CLEANING_RULES['height_max']) &
        (df_clean['weight'] >= CLEANING_RULES['weight_min']) & (df_clean['weight'] <= CLEANING_RULES['weight_max'])
    )

    return df_clean[valid_mask].copy()


def create_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cria as variáveis clínicas derivadas (IMC, Pressão de Pulso, PAM, Categorias e Scores)."""
    df_feat = df.copy()

    # 1. IMC e Classificação
    df_feat['bmi'] = df_feat['weight'] / ((df_feat['height'] / 100) ** 2)
    df_feat['bmi_category'] = np.select(
        [df_feat['bmi'] < 18.5, df_feat['bmi'] < 25.0, df_feat['bmi'] < 30.0],
        ['underweight', 'normal', 'overweight'],
        default='obese'
    )

    # 2. Indicadores Hemodinâmicos
    df_feat['pulse_pressure'] = df_feat['ap_hi'] - df_feat['ap_lo']
    df_feat['map_pressure'] = (df_feat['ap_hi'] + (2 * df_feat['ap_lo'])) / 3

    df_feat['bp_category'] = np.select(
        [
            (df_feat['ap_hi'] < 120) & (df_feat['ap_lo'] < 80),
            (df_feat['ap_hi'] < 130) & (df_feat['ap_lo'] < 80),
            (df_feat['ap_hi'] < 140) & (df_feat['ap_lo'] < 90)
        ],
        ['normal', 'elevated', 'hypertension_1'],
        default='hypertension_2'
    )

    # 3. Scores Compostos
    df_feat['metabolic_risk_score'] = (
        (df_feat['cholesterol'] - 1) +
        (df_feat['gluc'] - 1) +
        (df_feat['bmi'] >= 30.0).astype(int)
    )

    df_feat['lifestyle_risk_score'] = (
        df_feat['smoke'] +
        df_feat['alco'] +
        (df_feat['active'] == 0).astype(int)
    )

    df_feat['age_group'] = np.select(
        [df_feat['age'] < 45, df_feat['age'] <= 55],
        ['under_45', '45_to_55'],
        default='over_55'
    )

    return df_feat
