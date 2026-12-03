
"""
TFT-LCD 智能制造质量预测
模块二：回归模型与参数调优

主要功能：
1. 构建 Ridge 回归模型
2. 构建不同正则化强度的 Ridge 模型
3. 使用交叉验证评估模型
4. 使用 GridSearchCV 调整 Ridge 参数
5. 输出模型评价指标

设计原则：
- 适合高维、小样本回归问题
- 使用 Pipeline 防止数据泄漏
- 预处理器只在当前训练折中拟合
- 不使用测试集参与调参
"""

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.model_selection import (
    KFold,
    GridSearchCV,
    cross_validate
)
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    make_scorer
)


# ============================================================
# 一、交叉验证配置
# ============================================================

RANDOM_STATE = 42

N_SPLITS = 5


def get_cv(
    n_splits=N_SPLITS,
    random_state=RANDOM_STATE
):
    """
    构建 K 折交叉验证对象。

    使用 shuffle=True，
    避免原始数据排列顺序影响划分结果。
    """

    return KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )


# ============================================================
# 二、构建 Ridge 模型
# ============================================================

def build_ridge_model(
    preprocessor,
    alpha=5000
):
    """
    构建 Ridge 回归 Pipeline。

    参数：
        preprocessor：数据预处理器
        alpha：L2 正则化强度

    返回：
        Pipeline
    """

    model = Ridge(
        alpha=alpha,
        solver="lsqr"
    )

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                clone(preprocessor)
            ),
            (
                "model",
                model
            )
        ]
    )

    return pipeline


# ============================================================
# 三、基础模型集合
# ============================================================

def build_all_models(preprocessor):
    """
    构建基础回归模型集合。

    当前保留 Ridge 基准模型。

    后续可以根据实际实验结果，
    再增加其他回归算法。
    """

    models = {
        "Ridge": build_ridge_model(
            preprocessor,
            alpha=5000
        )
    }

    return models


# ============================================================
# 四、计算回归评价指标
# ============================================================

def calculate_regression_metrics(
    y_true,
    y_pred
):
    """
    计算回归模型评价指标。

    指标：
        MSE
        RMSE
        MAE
        R2
    """

    y_true = np.asarray(
        y_true,
        dtype=float
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float
    )

    mse = mean_squared_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(
        mse
    )

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    r2 = r2_score(
        y_true,
        y_pred
    )

    return {
        "MSE": float(mse),
        "RMSE": float(rmse),
        "MAE": float(mae),
        "R2": float(r2)
    }


# ============================================================
# 五、单个模型交叉验证
# ============================================================

def cross_validate_model(
    model,
    X,
    y,
    n_splits=N_SPLITS,
    random_state=RANDOM_STATE
):
    """
    对单个模型执行 K 折交叉验证。

    每一折：
        1. 克隆模型
        2. 使用训练折拟合预处理器
        3. 使用训练折训练模型
        4. 在验证折上预测
        5. 计算评价指标

    返回：
        平均指标字典
        每折指标DataFrame
    """

    cv = get_cv(
        n_splits,
        random_state
    )

    fold_results = []

    print("\n========== 模型交叉验证 ==========")

    for fold, (
        train_index,
        valid_index
    ) in enumerate(
        cv.split(X, y),
        start=1
    ):

        X_train_fold = X.iloc[
            train_index
        ]

        X_valid_fold = X.iloc[
            valid_index
        ]

        y_train_fold = y.iloc[
            train_index
        ]

        y_valid_fold = y.iloc[
            valid_index
        ]

        fold_model = clone(
            model
        )

        fold_model.fit(
            X_train_fold,
            y_train_fold
        )

        predictions = fold_model.predict(
            X_valid_fold
        )

        metrics = calculate_regression_metrics(
            y_valid_fold,
            predictions
        )

        fold_results.append(
            metrics
        )

        print(
            f"Fold {fold}: "
            f"MSE={metrics['MSE']:.6f}, "
            f"RMSE={metrics['RMSE']:.6f}, "
            f"R2={metrics['R2']:.6f}"
        )

    fold_df = pd.DataFrame(
        fold_results
    )

    mean_metrics = {
        column: float(
            fold_df[column].mean()
        )
        for column in fold_df.columns
    }

    print("\n平均交叉验证结果：")

    for name, value in mean_metrics.items():

        print(
            f"{name}: {value:.6f}"
        )

    return mean_metrics, fold_df


# ============================================================
# 六、比较基础模型
# ============================================================

def compare_models(
    models,
    X,
    y
):
    """
    比较模型集合中的回归模型。

    根据平均交叉验证 MSE 排序。

    注意：
    此函数仅用于模型比较。
    main.py 中不再重复调用它生成 OOF 预测。
    """

    results = []

    print("\n========== 基础模型比较 ==========")

    for model_name, model in models.items():

        print(
            f"\n正在评估模型：{model_name}"
        )

        metrics, fold_df = cross_validate_model(
            model,
            X,
            y
        )

        results.append({
            "Model": model_name,
            "MSE": metrics["MSE"],
            "RMSE": metrics["RMSE"],
            "MAE": metrics["MAE"],
            "R2": metrics["R2"]
        })

    result_df = pd.DataFrame(
        results
    )

    result_df = result_df.sort_values(
        by="MSE",
        ascending=True
    ).reset_index(drop=True)

    print("\n========== 基础模型比较结果 ==========")

    print(
        result_df.to_string(
            index=False
        )
    )

    return result_df


# ============================================================
# 七、Ridge 参数调优
# ============================================================

def tune_ridge(
    preprocessor,
    X,
    y
):
    """
    使用 GridSearchCV 对 Ridge 参数进行调优。

    搜索范围：
        alpha = 1000、3000、5000、8000、10000

    交叉验证：
        3折

    评分：
        neg_mean_squared_error

    返回：
        GridSearchCV 搜索对象
    """

    print("\n========== Ridge 参数调优 ==========")

    pipeline = build_ridge_model(
        preprocessor,
        alpha=5000
    )

    param_grid = {
        "model__alpha": [
            1000,
            3000,
            5000,
            8000,
            10000
        ]
    }

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="neg_mean_squared_error",
        cv=get_cv(
            n_splits=3,
            random_state=RANDOM_STATE
        ),
        n_jobs=1,
        verbose=1,
        return_train_score=True
    )

    search.fit(
        X,
        y
    )

    print("\nRidge 参数搜索完成。")

    print(
        f"最佳参数：{search.best_params_}"
    )

    print(
        f"最佳交叉验证 MSE：{-search.best_score_:.6f}"
    )

    return search


# ============================================================
# 八、提取参数搜索结果
# ============================================================

def get_ridge_search_results(search):
    """
    将 GridSearchCV 的结果整理成 DataFrame。

    返回：
        参数组合
        平均训练MSE
        平均验证MSE
        验证MSE标准差
    """

    results = pd.DataFrame(
        search.cv_results_
    )

    output = pd.DataFrame({
        "alpha": results[
            "param_model__alpha"
        ].astype(float),

        "train_MSE": -results[
            "mean_train_score"
        ],

        "validation_MSE": -results[
            "mean_test_score"
        ],

        "validation_MSE_std": results[
            "std_test_score"
        ]
    })

    output = output.sort_values(
        by="validation_MSE",
        ascending=True
    ).reset_index(drop=True)

    return output


# ============================================================
# 九、独立测试
# ============================================================

if __name__ == "__main__":

    from sklearn.datasets import make_regression

    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer

    from sklearn.pipeline import Pipeline

    X_array, y_array = make_regression(
        n_samples=200,
        n_features=30,
        noise=10,
        random_state=RANDOM_STATE
    )

    X_demo = pd.DataFrame(
        X_array
    )

    y_demo = pd.Series(
        y_array
    )

    demo_preprocessor = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    demo_model = build_ridge_model(
        demo_preprocessor,
        alpha=100
    )

    metrics, fold_df = cross_validate_model(
        demo_model,
        X_demo,
        y_demo,
        n_splits=5
    )

    print("\n模型模块独立测试完成。")
