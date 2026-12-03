
"""
TFT-LCD 智能制造质量预测

主程序 main.py

项目流程：

1. 数据读取与检查
2. 数据预处理
3. Ridge 基准模型
4. Ridge 参数调优
5. 自定义 Bagging 集成学习
6. 自定义 Boosting 集成学习
7. OOF 交叉验证
8. 模型比较与选择
9. 残差分析
10. 全量训练
11. 测试集预测
12. 最终测试集评估

注意：
测试集答案仅在模型选择和预测完成后使用。
"""


import gc
import warnings

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline

from sklearn.exceptions import ConvergenceWarning

# ============================================================
# 一、导入项目模块
# ============================================================

from data_processing import (
    load_data,
    data_overview,
    split_features_target,
    build_preprocessor,
    load_test_answers,
    align_test_answers
)

from models import (
    build_ridge_model,
    tune_ridge
)

from ensemble import (
    build_ensemble_models
)

from evaluation import (
    get_oof_predictions,
    calculate_metrics,
    print_metrics,
    residual_analysis,
    plot_residuals_vs_fitted,
    plot_residual_distribution,
    residual_bin_analysis,
    save_oof_predictions,
    save_test_predictions,
    evaluate_test_predictions,
    save_model_comparison
)


# ============================================================
# 二、全局配置
# ============================================================

RANDOM_STATE = 42

N_SPLITS = 5

# 是否执行 Ridge 参数调优
RUN_RIDGE_TUNING = True

# 是否执行集成模型
RUN_ENSEMBLE = True

# 是否在最终阶段使用测试答案评估
RUN_TEST_EVALUATION = True

# 是否保存各模型的 OOF 预测结果
SAVE_ALL_OOF = True


# ============================================================
# 三、辅助函数
# ============================================================

def print_section(title):
    """
    打印程序分段标题。
    """

    print("\n")

    print("=" * 65)

    print(title)

    print("=" * 65)


def create_pipeline(
    preprocessor,
    estimator
):
    """
    将数据预处理和模型组合成完整 Pipeline。

    每一折交叉验证都会独立拟合预处理器，
    避免验证集信息泄漏到训练过程中。
    """

    return Pipeline([

        (
            "preprocessor",
            clone(preprocessor)
        ),

        (
            "model",
            estimator
        )

    ])


def get_best_model_name(results):
    """
    根据 OOF MSE 选择最优模型。

    MSE 越小越好。
    """

    if not results:

        raise ValueError(
            "没有可用于比较的模型结果。"
        )

    best_name = min(
        results,
        key=lambda name: results[name]["metrics"]["MSE"]
    )

    return best_name


# ============================================================
# 四、主程序
# ============================================================

def main():

    warnings.filterwarnings(
        "ignore",
        category=ConvergenceWarning
    )

    # --------------------------------------------------------
    # 第一阶段：读取数据
    # --------------------------------------------------------

    print_section(
        "第一阶段：读取训练集和测试集"
    )

    train_df, test_df = load_data()

    print(
        "\n训练集形状：",
        train_df.shape
    )

    print(
        "测试集形状：",
        test_df.shape
    )

    # --------------------------------------------------------
    # 第二阶段：数据基本情况检查
    # --------------------------------------------------------

    print_section(
        "第二阶段：数据基本情况检查"
    )

    data_overview(
        train_df,
        test_df
    )

    # --------------------------------------------------------
    # 第三阶段：分离特征、目标变量和ID
    # --------------------------------------------------------

    print_section(
        "第三阶段：分离特征与目标变量"
    )

    (
        X_train,
        y_train,
        X_test,
        train_ids,
        test_ids
    ) = split_features_target(
        train_df,
        test_df
    )

    print(
        "\n训练特征形状：",
        X_train.shape
    )

    print(
        "训练目标形状：",
        y_train.shape
    )

    print(
        "测试特征形状：",
        X_test.shape
    )

    print(
        "训练集ID数量：",
        len(train_ids)
    )

    print(
        "测试集ID数量：",
        len(test_ids)
    )

    if X_train.shape[1] != X_test.shape[1]:

        raise ValueError(
            "训练集与测试集特征数量不一致。"
        )

    if not X_train.columns.equals(
        X_test.columns
    ):

        raise ValueError(
            "训练集与测试集特征列名或顺序不一致。"
        )

    if not np.isfinite(
        np.asarray(y_train, dtype=float)
    ).all():

        raise ValueError(
            "训练目标变量存在缺失值或无穷值。"
        )

    # --------------------------------------------------------
    # 第四阶段：建立数据预处理器
    # --------------------------------------------------------

    print_section(
        "第四阶段：建立数据预处理流程"
    )

    preprocessor = build_preprocessor(
        X_train
    )

    print(
        "数据预处理器构建完成。"
    )

    print(
        "包含数值特征处理、类别特征编码、"
        "缺失值填补、异常值截尾和标准化。"
    )

    # --------------------------------------------------------
    # 第五阶段：建立模型结果容器
    # --------------------------------------------------------

    model_results = {}

    oof_predictions_dict = {}

    fitted_model_templates = {}

    # --------------------------------------------------------
    # 第六阶段：Ridge 基准模型
    # --------------------------------------------------------

    print_section(
        "第五阶段：Ridge 基准模型"
    )

    ridge_baseline = build_ridge_model(
        preprocessor,
        alpha=5000
    )

    print(
        "开始执行 Ridge 基准模型 OOF 交叉验证..."
    )

    (
        ridge_oof,
        ridge_metrics,
        ridge_fold_metrics
    ) = get_oof_predictions(
        ridge_baseline,
        X_train,
        y_train,
        n_splits=N_SPLITS,
        random_state=RANDOM_STATE
    )

    model_results["Ridge_Baseline"] = {

        "metrics": ridge_metrics,

        "fold_metrics": ridge_fold_metrics

    }

    oof_predictions_dict[
        "Ridge_Baseline"
    ] = ridge_oof

    fitted_model_templates[
        "Ridge_Baseline"
    ] = ridge_baseline

    if SAVE_ALL_OOF:

        save_oof_predictions(
            train_ids,
            y_train,
            ridge_oof,
            "Ridge_Baseline"
        )

    del ridge_oof

    gc.collect()

    # --------------------------------------------------------
    # 第七阶段：Ridge 参数调优
    # --------------------------------------------------------

    if RUN_RIDGE_TUNING:

        print_section(
            "第六阶段：Ridge 参数调优"
        )

        print(
            "开始执行 Ridge GridSearchCV..."
        )

        ridge_search = tune_ridge(
            preprocessor,
            X_train,
            y_train
        )

        print(
            "\nRidge 最优参数：",
            ridge_search.best_params_
        )

        print(
            "Ridge 最佳交叉验证 MSE：",
            -ridge_search.best_score_
        )

        tuned_ridge = ridge_search.best_estimator_

        print(
            "\n开始执行调优后 Ridge 的 OOF 交叉验证..."
        )

        (
            tuned_oof,
            tuned_metrics,
            tuned_fold_metrics
        ) = get_oof_predictions(
            tuned_ridge,
            X_train,
            y_train,
            n_splits=N_SPLITS,
            random_state=RANDOM_STATE
        )

        model_results["Ridge_Tuned"] = {

            "metrics": tuned_metrics,

            "fold_metrics": tuned_fold_metrics

        }

        oof_predictions_dict[
            "Ridge_Tuned"
        ] = tuned_oof

        fitted_model_templates[
            "Ridge_Tuned"
        ] = tuned_ridge

        if SAVE_ALL_OOF:

            save_oof_predictions(
                train_ids,
                y_train,
                tuned_oof,
                "Ridge_Tuned"
            )

        del tuned_oof

        gc.collect()

    # --------------------------------------------------------
    # 第八阶段：自定义集成学习
    # --------------------------------------------------------

    if RUN_ENSEMBLE:

        print_section(
            "第七阶段：自定义集成学习模型"
        )

        ensemble_models = build_ensemble_models(
            random_state=RANDOM_STATE
        )

        for model_name, estimator in ensemble_models.items():

            print(
                f"\n开始训练集成模型：{model_name}"
            )

            pipeline_model = create_pipeline(
                preprocessor,
                estimator
            )

            (
                oof_pred,
                metrics,
                fold_metrics
            ) = get_oof_predictions(
                pipeline_model,
                X_train,
                y_train,
                n_splits=N_SPLITS,
                random_state=RANDOM_STATE
            )

            model_results[model_name] = {

                "metrics": metrics,

                "fold_metrics": fold_metrics

            }

            oof_predictions_dict[
                model_name
            ] = oof_pred

            fitted_model_templates[
                model_name
            ] = pipeline_model

            if SAVE_ALL_OOF:

                save_oof_predictions(
                    train_ids,
                    y_train,
                    oof_pred,
                    model_name
                )

            del oof_pred
            del pipeline_model

            gc.collect()

    # --------------------------------------------------------
    # 第九阶段：模型比较
    # --------------------------------------------------------

    print_section(
        "第八阶段：模型比较与选择"
    )

    comparison_rows = []

    for model_name, result in model_results.items():

        metrics = result["metrics"]

        row = {

            "Model": model_name,

            "MSE": metrics["MSE"],

            "RMSE": metrics["RMSE"],

            "MAE": metrics["MAE"],

            "R2": metrics["R2"]

        }

        comparison_rows.append(
            row
        )

    comparison_df = pd.DataFrame(
        comparison_rows
    )

    comparison_df = comparison_df.sort_values(
        by="MSE",
        ascending=True
    ).reset_index(
        drop=True
    )

    print(
        "\n模型交叉验证比较结果："
    )

    print(
        comparison_df.to_string(
            index=False
        )
    )

    save_model_comparison(
        comparison_df
    )

    # --------------------------------------------------------
    # 第十阶段：确定最优模型
    # --------------------------------------------------------

    print_section(
        "第九阶段：确定最优模型"
    )

    best_model_name = get_best_model_name(
        model_results
    )

    best_metrics = model_results[
        best_model_name
    ]["metrics"]

    print(
        "\n最优模型：",
        best_model_name
    )

    print_metrics(
        best_model_name,
        best_metrics
    )

    best_oof_predictions = oof_predictions_dict[
        best_model_name
    ]

    # --------------------------------------------------------
    # 第十一阶段：最优模型残差分析
    # --------------------------------------------------------

    print_section(
        "第十阶段：最优模型残差分析"
    )

    residual_analysis(
        y_train,
        best_oof_predictions,
        best_model_name
    )

    plot_residuals_vs_fitted(
        y_train,
        best_oof_predictions,
        best_model_name
    )

    plot_residual_distribution(
        y_train,
        best_oof_predictions,
        best_model_name
    )

    residual_bin_analysis(
        y_train,
        best_oof_predictions,
        n_bins=10,
        model_name=best_model_name
    )

    # --------------------------------------------------------
    # 第十二阶段：使用全部训练数据重新训练
    # --------------------------------------------------------

    print_section(
        "第十一阶段：使用全部训练数据重新训练最优模型"
    )

    final_model = clone(
        fitted_model_templates[
            best_model_name
        ]
    )

    print(
        "最终模型：",
        best_model_name
    )

    print(
        "开始使用全部训练数据进行拟合..."
    )

    final_model.fit(
        X_train,
        y_train
    )

    print(
        "最终模型训练完成。"
    )

    # --------------------------------------------------------
    # 第十三阶段：测试集预测
    # --------------------------------------------------------

    print_section(
        "第十二阶段：测试集预测"
    )

    print(
        "开始预测测试集..."
    )

    test_predictions = final_model.predict(
        X_test
    )

    test_predictions = np.asarray(
        test_predictions,
        dtype=float
    ).reshape(-1)

    if len(test_predictions) != len(test_ids):

        raise RuntimeError(
            "测试集预测数量与测试集ID数量不一致。"
        )

    if not np.isfinite(
        test_predictions
    ).all():

        raise RuntimeError(
            "测试集预测结果存在 NaN 或无穷值。"
        )

    print(
        "测试集预测完成。"
    )

    print(
        "预测样本数量：",
        len(test_predictions)
    )

    # 保存不依赖答案的测试集预测结果
    save_test_predictions(
        test_ids,
        test_predictions,
        best_model_name
    )

    # --------------------------------------------------------
    # 第十四阶段：最终测试集答案评估
    # --------------------------------------------------------

    if RUN_TEST_EVALUATION:

        print_section(
            "第十三阶段：最终测试集评估"
        )

        # 到这里模型选择、全量训练和预测已经完成
        # 现在才读取测试答案
        answers = load_test_answers()

        if answers is not None:

            y_test_true = align_test_answers(
                test_ids,
                answers
            )

            if y_test_true is not None:

                if len(y_test_true) != len(test_predictions):

                    raise ValueError(
                        "测试集答案数量与预测数量不一致。"
                    )

                test_metrics = evaluate_test_predictions(
                    y_test_true,
                    test_predictions,
                    best_model_name
                )

                print(
                    "\n最终测试集评估完成。"
                )

            else:

                print(
                    "测试答案无法与测试集ID正确匹配，"
                    "跳过最终测试集评估。"
                )

        else:

            print(
                "未找到测试集答案文件，"
                "已完成预测，但跳过最终评估。"
            )

    # --------------------------------------------------------
    # 第十五阶段：输出最终结果
    # --------------------------------------------------------

    print_section(
        "项目运行完成"
    )

    print(
        "最优模型：",
        best_model_name
    )

    print(
        "训练集 OOF MSE：",
        f"{best_metrics['MSE']:.8f}"
    )

    print(
        "训练集 OOF RMSE：",
        f"{best_metrics['RMSE']:.8f}"
    )

    print(
        "训练集 OOF MAE：",
        f"{best_metrics['MAE']:.8f}"
    )

    print(
        "训练集 OOF R2：",
        f"{best_metrics['R2']:.8f}"
    )

    print(
        "\n测试集预测数量：",
        len(test_predictions)
    )

    print(
        "\n结果保存目录：outputs/"
    )

    print(
        "\n所有流程执行完毕。"
    )


# ============================================================
# 六、程序入口
# ============================================================

if __name__ == "__main__":

    main()
