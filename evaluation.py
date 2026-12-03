
"""
TFT-LCD 智能制造质量预测
模块四：模型评估与结果分析

主要功能：
1. 回归模型评价指标
2. K折交叉验证与OOF预测
3. 残差分析
4. 残差可视化
5. 预测结果保存
6. 测试集评估

评价指标：
MSE、RMSE、MAE、R2
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone

from sklearn.model_selection import KFold

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


# ============================================================
# 一、路径配置
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "outputs"

FIGURE_DIR = OUTPUT_DIR / "figures"

PREDICTION_DIR = OUTPUT_DIR / "predictions"


FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PREDICTION_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 二、数据转换工具
# ============================================================

def to_numpy(data):
    """
    将 Pandas 或 NumPy 数据统一转换为数组。
    """

    if isinstance(data, (pd.Series, pd.DataFrame)):

        data = data.to_numpy()

    return np.asarray(
        data,
        dtype=float
    ).reshape(-1)


def get_rows(data, indices):
    """
    根据索引获取对应数据行。

    同时兼容 Pandas 和 NumPy。
    """

    if hasattr(data, "iloc"):

        return data.iloc[indices]

    return data[indices]


def safe_filename(name):
    """
    将模型名称转换为安全文件名。
    """

    invalid_chars = [
        "\\",
        "/",
        ":",
        "*",
        "?",
        '"',
        "<",
        ">",
        "|"
    ]

    result = str(name)

    for char in invalid_chars:

        result = result.replace(
            char,
            "_"
        )

    return result.replace(
        " ",
        "_"
    )


# ============================================================
# 三、回归评价指标
# ============================================================

def calculate_metrics(
    y_true,
    y_pred
):
    """
    计算回归模型评价指标。

    返回：
        MSE
        RMSE
        MAE
        R2
    """

    y_true = to_numpy(y_true)

    y_pred = to_numpy(y_pred)

    if len(y_true) != len(y_pred):

        raise ValueError(
            "真实值和预测值数量不一致。"
        )

    if not np.all(np.isfinite(y_true)):

        raise ValueError(
            "真实值中存在 NaN 或无穷值。"
        )

    if not np.all(np.isfinite(y_pred)):

        raise ValueError(
            "预测值中存在 NaN 或无穷值。"
        )

    mse = mean_squared_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(mse)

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


def print_metrics(
    model_name,
    metrics
):
    """
    格式化输出模型评价指标。
    """

    print(
        f"\n========== {model_name} 评价结果 =========="
    )

    print(
        f"MSE  : {metrics['MSE']:.8f}"
    )

    print(
        f"RMSE : {metrics['RMSE']:.8f}"
    )

    print(
        f"MAE  : {metrics['MAE']:.8f}"
    )

    print(
        f"R2   : {metrics['R2']:.8f}"
    )


# ============================================================
# 四、K折交叉验证与 OOF 预测
# ============================================================

def get_oof_predictions(
    model,
    X,
    y,
    n_splits=5,
    random_state=42
):
    """
    通过 KFold 生成 OOF（折外预测）。

    每一折：
        1. 使用其他折训练模型
        2. 对当前验证折进行预测
        3. 将预测值放回原始样本位置

    OOF预测可以减少直接使用训练集预测
    所带来的乐观偏差。

    返回：
        oof_predictions
        metrics
        fold_metrics
    """

    y_array = to_numpy(y)

    n_samples = len(y_array)

    if n_samples != len(X):

        raise ValueError(
            "X 和 y 的样本数量不一致。"
        )

    if n_splits < 2 or n_splits > n_samples:

        raise ValueError(
            "n_splits 必须在 [2, 样本数量] 范围内。"
        )

    kfold = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    oof_predictions = np.full(
        n_samples,
        np.nan,
        dtype=float
    )

    fold_metrics = []

    print(
        f"\n========== {n_splits} 折交叉验证 =========="
    )

    for fold, (
        train_indices,
        valid_indices
    ) in enumerate(
        kfold.split(X),
        start=1
    ):

        X_train = get_rows(
            X,
            train_indices
        )

        X_valid = get_rows(
            X,
            valid_indices
        )

        y_train = y_array[
            train_indices
        ]

        y_valid = y_array[
            valid_indices
        ]

        # 每一折创建独立模型
        fold_model = clone(
            model
        )

        # 训练
        fold_model.fit(
            X_train,
            y_train
        )

        # 验证集预测
        predictions = fold_model.predict(
            X_valid
        )

        predictions = to_numpy(
            predictions
        )

        oof_predictions[
            valid_indices
        ] = predictions

        # 当前折指标
        metrics = calculate_metrics(
            y_valid,
            predictions
        )

        metrics["Fold"] = fold

        fold_metrics.append(
            metrics
        )

        print(
            f"Fold {fold}: "
            f"MSE={metrics['MSE']:.8f}, "
            f"RMSE={metrics['RMSE']:.8f}, "
            f"MAE={metrics['MAE']:.8f}, "
            f"R2={metrics['R2']:.8f}"
        )

        del fold_model

    if np.isnan(oof_predictions).any():

        raise RuntimeError(
            "OOF预测存在未填充的位置。"
        )

    # 所有折外预测合并后统一计算指标
    overall_metrics = calculate_metrics(
        y_array,
        oof_predictions
    )

    print_metrics(
        "OOF总体结果",
        overall_metrics
    )

    return (
        oof_predictions,
        overall_metrics,
        fold_metrics
    )


# ============================================================
# 五、残差分析
# ============================================================

def residual_analysis(
    y_true,
    y_pred,
    model_name="Model"
):
    """
    计算并输出残差统计信息。

    残差定义：

        residual = 真实值 - 预测值

    重点关注：
        1. 残差均值是否接近0
        2. 残差标准差
        3. 最大正残差
        4. 最小负残差
        5. 残差是否存在系统性偏差
    """

    y_true = to_numpy(y_true)

    y_pred = to_numpy(y_pred)

    residuals = (
        y_true - y_pred
    )

    result = {

        "Mean": float(
            np.mean(residuals)
        ),

        "Std": float(
            np.std(residuals)
        ),

        "Min": float(
            np.min(residuals)
        ),

        "Max": float(
            np.max(residuals)
        ),

        "Median": float(
            np.median(residuals)
        ),

        "MAE": float(
            np.mean(
                np.abs(residuals)
            )
        )

    }

    print(
        f"\n========== {model_name} 残差分析 =========="
    )

    for key, value in result.items():

        print(
            f"{key}: {value:.8f}"
        )

    if abs(result["Mean"]) < 1e-6:

        print(
            "残差均值接近0。"
        )

    elif result["Mean"] > 0:

        print(
            "残差均值为正，模型整体存在低估倾向。"
        )

    else:

        print(
            "残差均值为负，模型整体存在高估倾向。"
        )

    return residuals, result


# ============================================================
# 六、残差-拟合值图
# ============================================================

def plot_residuals_vs_fitted(
    y_true,
    y_pred,
    model_name="Model"
):
    """
    绘制残差-拟合值图。

    用于判断：

    1. 残差是否随机分布
    2. 是否存在U型或弯曲趋势
    3. 是否存在漏斗型异方差
    4. 是否存在系统性偏差
    """

    y_true = to_numpy(y_true)

    y_pred = to_numpy(y_pred)

    residuals = (
        y_true - y_pred
    )

    filename = (
        safe_filename(model_name)
        +
        "_残差拟合图.png"
    )

    save_path = (
        FIGURE_DIR / filename
    )

    plt.figure(
        figsize=(9, 6)
    )

    plt.scatter(
        y_pred,
        residuals,
        alpha=0.6,
        s=28
    )

    # 零残差参考线
    plt.axhline(
        y=0,
        linestyle="--",
        linewidth=1.5
    )

    # 添加二次趋势线，辅助观察弯曲趋势
    if len(y_pred) >= 10 and np.unique(y_pred).size >= 3:

        try:

            coefficients = np.polyfit(
                y_pred,
                residuals,
                deg=2
            )

            x_line = np.linspace(
                np.min(y_pred),
                np.max(y_pred),
                200
            )

            y_line = np.polyval(
                coefficients,
                x_line
            )

            plt.plot(
                x_line,
                y_line,
                linewidth=2,
                label="Quadratic Trend"
            )

            plt.legend()

        except np.linalg.LinAlgError:

            pass

    plt.xlabel(
        "Fitted Values"
    )

    plt.ylabel(
        "Residuals"
    )

    plt.title(
        f"{model_name} - Residuals vs Fitted"
    )

    plt.grid(
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"残差拟合图已保存：{save_path}"
    )

    return save_path


# ============================================================
# 七、残差分布图
# ============================================================

def plot_residual_distribution(
    y_true,
    y_pred,
    model_name="Model"
):
    """
    绘制残差直方图。

    用于观察：
        - 残差是否集中在0附近
        - 残差是否近似对称
        - 是否存在明显偏态
        - 是否存在异常残差
    """

    y_true = to_numpy(y_true)

    y_pred = to_numpy(y_pred)

    residuals = (
        y_true - y_pred
    )

    filename = (
        safe_filename(model_name)
        +
        "_残差分布图.png"
    )

    save_path = (
        FIGURE_DIR / filename
    )

    plt.figure(
        figsize=(9, 6)
    )

    plt.hist(
        residuals,
        bins=30,
        edgecolor="black",
        alpha=0.75
    )

    plt.axvline(
        0,
        linestyle="--",
        linewidth=1.5
    )

    plt.xlabel(
        "Residuals"
    )

    plt.ylabel(
        "Frequency"
    )

    plt.title(
        f"{model_name} - Residual Distribution"
    )

    plt.grid(
        alpha=0.25
    )

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"残差分布图已保存：{save_path}"
    )

    return save_path


# ============================================================
# 八、残差分箱分析
# ============================================================

def residual_bin_analysis(
    y_true,
    y_pred,
    n_bins=10,
    model_name="Model"
):
    """
    按照预测值大小进行分箱。

    每个区间统计：

        1. 样本数量
        2. 平均预测值
        3. 平均真实值
        4. 平均残差
        5. 残差标准差
        6. 平均绝对残差

    作用：

    检查不同预测区间的误差变化。

    如果残差均值呈现弯曲变化，
    可能存在非线性拟合不足。

    如果残差标准差随预测值增大，
    可能存在异方差或漏斗型趋势。
    """

    y_true = to_numpy(y_true)

    y_pred = to_numpy(y_pred)

    residuals = (
        y_true - y_pred
    )

    df = pd.DataFrame({

        "真实值": y_true,

        "预测值": y_pred,

        "残差": residuals,

        "绝对残差": np.abs(
            residuals
        )

    })

    # 分位数分箱
    df["预测区间"] = pd.qcut(
        df["预测值"],
        q=n_bins,
        duplicates="drop"
    )

    result = (
        df.groupby(
            "预测区间",
            observed=False
        )
        .agg(
            样本数=("残差", "count"),
            平均预测值=("预测值", "mean"),
            平均真实值=("真实值", "mean"),
            平均残差=("残差", "mean"),
            残差标准差=("残差", "std"),
            平均绝对残差=("绝对残差", "mean")
        )
        .reset_index()
    )

    filename = (
        safe_filename(model_name)
        +
        "_残差分箱分析.csv"
    )

    save_path = (
        OUTPUT_DIR / filename
    )

    result.to_csv(
        save_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"\n========== {model_name} 残差分箱分析 =========="
    )

    print(
        result.to_string(
            index=False
        )
    )

    print(
        f"\n残差分箱结果已保存：{save_path}"
    )

    return result


# ============================================================
# 九、保存 OOF 预测结果
# ============================================================

def save_oof_predictions(
    ids,
    y_true,
    y_pred,
    model_name="Model"
):
    """
    保存训练集 OOF 预测结果。

    保留原始行顺序和重复ID，
    不根据ID进行去重。
    """

    ids = np.asarray(
        ids
    ).reshape(-1)

    y_true = to_numpy(
        y_true
    )

    y_pred = to_numpy(
        y_pred
    )

    if not (
        len(ids)
        ==
        len(y_true)
        ==
        len(y_pred)
    ):

        raise ValueError(
            "ID、真实值和预测值数量不一致。"
        )

    result = pd.DataFrame({

        "ID": ids,

        "Actual": y_true,

        "Predicted": y_pred,

        "Residual": (
            y_true - y_pred
        )

    })

    filename = (
        safe_filename(model_name)
        +
        "_OOF预测结果.csv"
    )

    save_path = (
        PREDICTION_DIR / filename
    )

    result.to_csv(
        save_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"OOF预测结果已保存：{save_path}"
    )

    return save_path


# ============================================================
# 十、保存测试集预测结果
# ============================================================

def save_test_predictions(
    test_ids,
    predictions,
    model_name="Final_Model"
):
    """
    保存测试集预测结果。

    注意：
        1. 保留测试集原始ID顺序
        2. 不删除重复ID
        3. 不在此处使用测试答案
    """

    test_ids = np.asarray(
        test_ids
    ).reshape(-1)

    predictions = to_numpy(
        predictions
    )

    if len(test_ids) != len(predictions):

        raise ValueError(
            "测试集ID和预测结果数量不一致。"
        )

    result = pd.DataFrame({

        "ID": test_ids,

        "Prediction": predictions

    })

    filename = (
        safe_filename(model_name)
        +
        "_测试集预测结果.csv"
    )

    save_path = (
        PREDICTION_DIR / filename
    )

    result.to_csv(
        save_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"测试集预测结果已保存：{save_path}"
    )

    return save_path


# ============================================================
# 十一、测试集最终评估
# ============================================================

def evaluate_test_predictions(
    y_true,
    y_pred,
    model_name="Final_Model"
):
    """
    在模型选择和最终训练完成后，
    使用测试集答案进行最终评估。

    返回：
        metrics
    """

    metrics = calculate_metrics(
        y_true,
        y_pred
    )

    print_metrics(
        f"{model_name} 测试集",
        metrics
    )

    result = pd.DataFrame([

        metrics

    ])

    filename = (
        safe_filename(model_name)
        +
        "_测试集评估指标.csv"
    )

    save_path = (
        OUTPUT_DIR / filename
    )

    result.to_csv(
        save_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"测试集评估指标已保存：{save_path}"
    )

    return metrics


# ============================================================
# 十二、模型比较结果保存
# ============================================================

def save_model_comparison(
    comparison_results
):
    """
    保存多个模型的交叉验证比较结果。

    comparison_results 可以是：
        Pandas DataFrame
        字典列表
    """

    if isinstance(
        comparison_results,
        pd.DataFrame
    ):

        result = comparison_results.copy()

    else:

        result = pd.DataFrame(
            comparison_results
        )

    if "MSE" in result.columns:

        result = result.sort_values(
            by="MSE",
            ascending=True
        )

    save_path = (
        OUTPUT_DIR
        /
        "模型交叉验证比较结果.csv"
    )

    result.to_csv(
        save_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"\n模型比较结果已保存：{save_path}"
    )

    return save_path


# ============================================================
# 十三、独立测试
# ============================================================

if __name__ == "__main__":

    from sklearn.datasets import make_regression

    from sklearn.pipeline import Pipeline

    from sklearn.preprocessing import StandardScaler

    from sklearn.linear_model import Ridge

    X_demo, y_demo = make_regression(
        n_samples=200,
        n_features=20,
        noise=10,
        random_state=42
    )

    demo_model = Pipeline([

        (
            "scaler",
            StandardScaler()
        ),

        (
            "ridge",
            Ridge(alpha=10)
        )

    ])

    print(
        "\n========== Evaluation 模块独立测试 =========="
    )

    oof_pred, metrics, fold_metrics = get_oof_predictions(
        demo_model,
        X_demo,
        y_demo,
        n_splits=5
    )

    residual_analysis(
        y_demo,
        oof_pred,
        "Demo_Ridge"
    )

    plot_residuals_vs_fitted(
        y_demo,
        oof_pred,
        "Demo_Ridge"
    )

    plot_residual_distribution(
        y_demo,
        oof_pred,
        "Demo_Ridge"
    )

    residual_bin_analysis(
        y_demo,
        oof_pred,
        n_bins=10,
        model_name="Demo_Ridge"
    )

    save_oof_predictions(
        np.arange(len(y_demo)),
        y_demo,
        oof_pred,
        "Demo_Ridge"
    )

    print(
        "\nEvaluation 模块独立测试完成。"
    )
