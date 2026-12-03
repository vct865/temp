from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)

train = pd.read_excel(ROOT / "训练集.xlsx")
test = pd.read_excel(ROOT / "测试集.xlsx")

target = "Value"
id_col = "ID"
feature_cols = [c for c in train.columns if c not in (id_col, target)]
test_feature_cols = [c for c in test.columns if c != id_col]

summary = {
    "train_shape": list(train.shape),
    "test_shape": list(test.shape),
    "feature_count": len(feature_cols),
    "feature_order_matches": feature_cols == test_feature_cols,
    "train_duplicate_id_rows": int(train[id_col].duplicated().sum()),
    "test_duplicate_id_rows": int(test[id_col].duplicated().sum()),
    "train_duplicate_full_rows": int(train.duplicated().sum()),
    "train_target": train[target].describe().to_dict(),
    "train_missing_feature_cells": int(train[feature_cols].isna().sum().sum()),
    "test_missing_feature_cells": int(test[test_feature_cols].isna().sum().sum()),
    "train_missing_rate_mean": float(train[feature_cols].isna().mean().mean()),
    "test_missing_rate_mean": float(test[test_feature_cols].isna().mean().mean()),
    "train_all_missing_features": int(train[feature_cols].isna().all().sum()),
    "train_constant_features": int((train[feature_cols].nunique(dropna=True) <= 1).sum()),
    "categorical_features": train[feature_cols].select_dtypes(include=["object", "category"]).columns.tolist(),
}
(OUT / "data_audit.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
)
pd.DataFrame({
    "feature": feature_cols,
    "train_missing_rate": train[feature_cols].isna().mean().values,
    "test_missing_rate": test[test_feature_cols].isna().mean().values,
    "train_nunique": train[feature_cols].nunique(dropna=True).values,
}).to_csv(OUT / "feature_quality.csv", index=False, encoding="utf-8-sig")

print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
print(f"审计文件已写入：{OUT}")
