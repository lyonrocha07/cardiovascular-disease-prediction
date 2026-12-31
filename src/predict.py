import joblib
import pandas as pd
from src.features import create_clinical_features

class CardiovascularPredictor:
    def __init__(self, model_path: str = 'models/cardio_pipeline_v1.joblib'):
        self.artefatos = joblib.load(model_path)
        self.model = self.artefatos['model']
        self.rs = self.artefatos['robust_scaler']
        self.robust_cols = self.artefatos['robust_cols']
        self.mms = self.artefatos['minmax_scaler']
        self.min_max_cols = self.artefatos['minmax_cols']
        self.ohe = self.artefatos['encoder']
        self.one_hot_cols = self.artefatos['one_hot_cols']
        self.rejected_columns = self.artefatos['rejected_columns']
        self.feature_order = self.artefatos['feature_order']
        self.threshold = self.artefatos['threshold']

    def predict_patient(self, patient_data: dict) -> dict:
        """Recebe um dicionário com os dados do paciente e retorna a probabilidade e o diagnóstico."""
        df = pd.DataFrame([patient_data])

        # Garante colunas auxiliares caso não sejam informadas na interface simplificada
        for col_default in ['gender', 'smoke', 'alco']:
            if col_default not in df.columns:
                df[col_default] = 0

        # 1. Criação das features clínicas
        df_feat = create_clinical_features(df)

        # 2. Remoção das colunas rejeitadas
        cols_to_drop = [c for c in self.rejected_columns if c in df_feat.columns]
        X = df_feat.drop(columns=cols_to_drop)

        # 3. Rescaling e One-Hot Encoding
        X[self.robust_cols] = self.rs.transform(X[self.robust_cols])
        X[self.min_max_cols] = self.mms.transform(X[self.min_max_cols])

        X_enc = pd.DataFrame(
            self.ohe.transform(X[self.one_hot_cols]),
            columns=self.ohe.get_feature_names_out(self.one_hot_cols),
            index=X.index
        )
        X = pd.concat([X.drop(columns=self.one_hot_cols), X_enc], axis=1)

        # 4. Ordena colunas exatamente como no treino
        X = X[self.feature_order]

        # 5. Predição
        prob = float(self.model.predict_proba(X)[0, 1])
        high_risk = prob >= self.threshold

        return {
            'probability': prob,
            'high_risk': high_risk,
            'threshold': self.threshold,
            'bmi': float(df_feat['bmi'].iloc[0]),
            'map_pressure': float(df_feat['map_pressure'].iloc[0]),
            'bp_category': str(df_feat['bp_category'].iloc[0])
        }
