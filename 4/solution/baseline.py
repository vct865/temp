from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)

train = pd.read_excel(ROOT / "训练集.xlsx")
test = pd.read_excel(ROOT / "测试集.xlsx")
X = train.drop(columns=["ID", "Value"])
y = train["Value"]
X_test = test.drop(columns=["ID"])

cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]

numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler(with_mean=False)),
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipe, num_cols),
    ("categorical", categorical_pipe, cat_cols),
], sparse_threshold=1.0)

model = Pipeline([
    ("preprocess", preprocessor),
    ("variance", VarianceThreshold()),
    ("select", SelectKBest(score_func=f_regression, k=100)),
    ("regressor", Ridge(alpha=10.0)),
])

cv = KFold(n_splits=3, shuffle=True, random_state=42)
started = time.time()
fold_mse = -cross_val_score(
    model, X, y, cv=cv, scoring="neg_mean_squared_error", n_jobs=1
)
model.fit(X, y)
pred = model.predict(X_test)

result = pd.DataFrame({"ID": test["ID"], "Value": pred})
result.to_csv(OUT / "ridge_baseline_predictions.csv", index=False, encoding="utf-8-sig")
metrics = {
    "model": "Ridge",
    "fold_mse": fold_mse.tolist(),
    "cv_mse_mean": float(fold_mse.mean()),
    "cv_mse_std": float(fold_mse.std()),
    "selected_features": 100,
    "ridge_alpha": 10.0,
    "elapsed_seconds": round(time.time() - started, 2),
}
(OUT / "ridge_baseline_metrics.json").write_text(
    json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(metrics, ensure_ascii=False, indent=2))
print(f"预测文件：{OUT / 'ridge_baseline_predictions.csv'}")
