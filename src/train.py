import os
import joblib
import pandas as pd
import lightgbm as lgb
from sklearn import model_selection as ms
from sklearn import preprocessing as pp
from sklearn import metrics as mt

from src.features import CLEANING_RULES, clean_medical_data, create_clinical_features

def run_training(data_path: str = 'data/raw/cardio_train.csv', model_output_path: str = 'models/cardio_pipeline_v1.joblib'):
    print("1. Carregando dados brutos...")
    df_raw = pd.read_csv(data_path, sep=';')

    X = df_raw.drop(columns='cardio')
    y = df_raw['cardio']
    df_train, df_test, y_train, y_test = ms.train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("2. Limpando outliers fisiológicos e criando features clínicas...")
    train_full = pd.concat([df_train, y_train], axis=1)
    train_clean = clean_medical_data(train_full, age_in_days=True)
    train_feat = create_clinical_features(train_clean)

    rejected_columns = ['age_group', 'alco', 'gender', 'lifestyle_risk_score', 'smoke']
    train_selected = train_feat.drop(columns=[c for c in rejected_columns if c in train_feat.columns])

    X_tr = train_selected.drop(columns='cardio')
    y_tr = train_selected['cardio'].astype(int)

    print("3. Aplicando Rescaling e One-Hot Encoding...")
    robust_cols = ['weight', 'ap_lo', 'bmi', 'pulse_pressure', 'map_pressure', 'metabolic_risk_score']
    min_max_cols = ['age', 'height', 'ap_hi']
    one_hot_cols = ['bmi_category', 'bp_category', 'cholesterol', 'gluc']

    rs = pp.RobustScaler()
    X_tr[robust_cols] = rs.fit_transform(X_tr[robust_cols])

    mms = pp.MinMaxScaler()
    X_tr[min_max_cols] = mms.fit_transform(X_tr[min_max_cols])

    ohe = pp.OneHotEncoder(sparse_output=False, handle_unknown='ignore', drop='if_binary')
    X_tr_enc = pd.DataFrame(ohe.fit_transform(X_tr[one_hot_cols]), columns=ohe.get_feature_names_out(one_hot_cols), index=X_tr.index)
    X_tr = pd.concat([X_tr.drop(columns=one_hot_cols), X_tr_enc], axis=1)

    print("4. Treinando modelo campeão LightGBM...")
    champion_model = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.03,
        max_depth=5,
        num_leaves=20,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    champion_model.fit(X_tr, y_tr)

    # Avaliação no conjunto inédito de teste
    test_full = pd.concat([df_test, y_test], axis=1)
    test_clean = clean_medical_data(test_full, age_in_days=True)
    test_feat = create_clinical_features(test_clean).drop(columns=[c for c in rejected_columns if c in test_clean.columns])

    X_te = test_feat.drop(columns='cardio')
    y_te = test_feat['cardio'].astype(int)

    X_te[robust_cols] = rs.transform(X_te[robust_cols])
    X_te[min_max_cols] = mms.transform(X_te[min_max_cols])
    X_te_enc = pd.DataFrame(ohe.transform(X_te[one_hot_cols]), columns=ohe.get_feature_names_out(one_hot_cols), index=X_te.index)
    X_te = pd.concat([X_te.drop(columns=one_hot_cols), X_te_enc], axis=1)[X_tr.columns]

    threshold = 0.4425
    probs_test = champion_model.predict_proba(X_te)[:, 1]
    preds_test = (probs_test >= threshold).astype(int)

    print(f"5. Desempenho no Teste -> ROC-AUC: {mt.roc_auc_score(y_te, probs_test):.4f} | Recall: {mt.recall_score(y_te, preds_test):.4f}")

    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
    pipeline_artefatos = {
        'model': champion_model,
        'robust_scaler': rs,
        'robust_cols': robust_cols,
        'minmax_scaler': mms,
        'minmax_cols': min_max_cols,
        'encoder': ohe,
        'one_hot_cols': one_hot_cols,
        'cleaning_rules': CLEANING_RULES,
        'rejected_columns': rejected_columns,
        'feature_order': X_tr.columns.tolist(),
        'threshold': threshold
    }
    joblib.dump(pipeline_artefatos, model_output_path)
    print(f"Pipeline salvo com sucesso em '{model_output_path}'!")

if __name__ == '__main__':
    run_training()
