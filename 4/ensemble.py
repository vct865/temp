
"""
TFT-LCD 智能制造质量预测
模块三：自定义集成学习算法

实现算法：

1. ManualBaggingRegressor
   - Bootstrap 有放回抽样
   - 随机特征抽样
   - 训练多棵决策树
   - 多模型预测结果取平均

2. ManualGradientBoostingRegressor
   - 使用目标变量均值初始化
   - 逐轮计算残差
   - 使用弱学习器拟合残差
   - 使用学习率更新预测值
   - 最终累加各轮预测结果

注意：
这两个算法均为手动实现，
不直接调用 sklearn 的 BaggingRegressor
或 GradientBoostingRegressor。
"""

import numpy as np
import pandas as pd

from scipy import sparse

from sklearn.base import (
    BaseEstimator,
    RegressorMixin
)

from sklearn.tree import DecisionTreeRegressor

from sklearn.utils.validation import (
    check_is_fitted,
    check_X_y,
    check_array
)


# ============================================================
# 一、输入数据转换
# ============================================================

def convert_to_dense(X):
    """
    将输入数据转换为 NumPy 二维数组。

    兼容：
        NumPy
        Pandas
        SciPy sparse matrix

    当前预处理器使用 dense 输出，
    此函数保留稀疏输入兼容能力。
    """

    if sparse.issparse(X):

        X = X.toarray()

    elif isinstance(X, pd.DataFrame):

        X = X.to_numpy()

    X = np.asarray(
        X,
        dtype=np.float64
    )

    if X.ndim != 2:

        raise ValueError(
            "输入特征必须是二维矩阵。"
        )

    return X


# ============================================================
# 二、手动实现 Bagging 回归
# ============================================================

class ManualBaggingRegressor(
    BaseEstimator,
    RegressorMixin
):
    """
    手动实现 Bagging 回归算法。

    算法流程：

    1. 从原始训练集中 Bootstrap 抽样
    2. 随机选择部分特征
    3. 使用抽样数据训练决策树
    4. 重复训练多棵决策树
    5. 预测时对所有树的预测值取平均

    参数：
        n_estimators：基学习器数量
        max_samples：每棵树的抽样比例
        max_features：每棵树使用的特征比例
        max_depth：决策树最大深度
        min_samples_leaf：叶节点最小样本数
        random_state：随机种子
    """

    def __init__(
        self,
        n_estimators=20,
        max_samples=0.8,
        max_features=0.2,
        max_depth=4,
        min_samples_leaf=3,
        random_state=42
    ):

        self.n_estimators = n_estimators

        self.max_samples = max_samples

        self.max_features = max_features

        self.max_depth = max_depth

        self.min_samples_leaf = min_samples_leaf

        self.random_state = random_state

    # --------------------------------------------------------
    # 模型训练
    # --------------------------------------------------------

    def fit(
        self,
        X,
        y
    ):

        X = convert_to_dense(X)

        X, y = check_X_y(
            X,
            y,
            accept_sparse=False,
            dtype=np.float64
        )

        n_samples, n_features = X.shape

        if self.n_estimators < 1:

            raise ValueError(
                "n_estimators 必须大于0。"
            )

        if not 0 < self.max_samples <= 1:

            raise ValueError(
                "max_samples 必须在 (0, 1] 范围内。"
            )

        if not 0 < self.max_features <= 1:

            raise ValueError(
                "max_features 必须在 (0, 1] 范围内。"
            )

        self.n_features_in_ = n_features

        rng = np.random.RandomState(
            self.random_state
        )

        # Bootstrap抽样样本数量
        sample_size = max(
            1,
            int(
                n_samples * self.max_samples
            )
        )

        # 每棵树随机选择的特征数量
        feature_size = max(
            1,
            int(
                n_features * self.max_features
            )
        )

        self.estimators_ = []

        self.feature_indices_ = []

        self.bootstrap_indices_ = []

        # ----------------------------------------------------
        # Bootstrap 集成训练
        # ----------------------------------------------------

        for i in range(
            self.n_estimators
        ):

            # 有放回抽样
            sample_indices = rng.choice(
                n_samples,
                size=sample_size,
                replace=True
            )

            # 随机选择特征
            feature_indices = rng.choice(
                n_features,
                size=feature_size,
                replace=False
            )

            X_bootstrap = X[
                sample_indices
            ][:, feature_indices]

            y_bootstrap = y[
                sample_indices
            ]

            # 训练基学习器
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=(
                    self.random_state + i
                )
            )

            tree.fit(
                X_bootstrap,
                y_bootstrap
            )

            self.estimators_.append(
                tree
            )

            self.feature_indices_.append(
                feature_indices
            )

            self.bootstrap_indices_.append(
                sample_indices
            )

        return self

    # --------------------------------------------------------
    # 模型预测
    # --------------------------------------------------------

    def predict(self, X):

        check_is_fitted(
            self,
            [
                "estimators_",
                "feature_indices_"
            ]
        )

        X = convert_to_dense(X)

        X = check_array(
            X,
            accept_sparse=False,
            dtype=np.float64
        )

        if X.shape[1] != self.n_features_in_:

            raise ValueError(
                "预测数据的特征数量与训练数据不一致。"
            )

        predictions = []

        for tree, feature_indices in zip(
            self.estimators_,
            self.feature_indices_
        ):

            X_selected = X[
                :,
                feature_indices
            ]

            tree_prediction = tree.predict(
                X_selected
            )

            predictions.append(
                tree_prediction
            )

        predictions = np.asarray(
            predictions
        )

        # 多棵树预测结果平均
        final_prediction = np.mean(
            predictions,
            axis=0
        )

        return final_prediction


# ============================================================
# 三、手动实现 Gradient Boosting 回归
# ============================================================

class ManualGradientBoostingRegressor(
    BaseEstimator,
    RegressorMixin
):
    """
    手动实现梯度提升回归算法。

    算法流程：

    1. 使用训练集目标变量均值初始化预测值
    2. 计算当前残差
    3. 使用决策树拟合残差
    4. 使用学习率更新预测值
    5. 重复上述步骤
    6. 最终预测值由初始值和各轮弱学习器累加得到

    参数：
        n_estimators：提升轮数
        learning_rate：学习率
        max_depth：弱学习器最大深度
        min_samples_leaf：叶节点最小样本数
        random_state：随机种子
    """

    def __init__(
        self,
        n_estimators=20,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=5,
        random_state=42
    ):

        self.n_estimators = n_estimators

        self.learning_rate = learning_rate

        self.max_depth = max_depth

        self.min_samples_leaf = min_samples_leaf

        self.random_state = random_state

    # --------------------------------------------------------
    # 模型训练
    # --------------------------------------------------------

    def fit(
        self,
        X,
        y
    ):

        X = convert_to_dense(X)

        X, y = check_X_y(
            X,
            y,
            accept_sparse=False,
            dtype=np.float64
        )

        if self.n_estimators < 1:

            raise ValueError(
                "n_estimators 必须大于0。"
            )

        if not 0 < self.learning_rate <= 1:

            raise ValueError(
                "learning_rate 必须在 (0, 1] 范围内。"
            )

        self.n_features_in_ = X.shape[1]

        # ----------------------------------------------------
        # 1. 初始预测值
        # ----------------------------------------------------

        self.init_prediction_ = float(
            np.mean(y)
        )

        current_prediction = np.full(
            shape=len(y),
            fill_value=self.init_prediction_,
            dtype=float
        )

        self.estimators_ = []

        self.train_mse_history_ = []

        # ----------------------------------------------------
        # 2. 逐轮训练弱学习器
        # ----------------------------------------------------

        for iteration in range(
            self.n_estimators
        ):

            # 当前残差
            residual = (
                y - current_prediction
            )

            # 弱学习器拟合残差
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=(
                    self.random_state + iteration
                )
            )

            tree.fit(
                X,
                residual
            )

            # 训练集上的残差预测
            residual_prediction = tree.predict(
                X
            )

            # 根据学习率更新当前预测值
            current_prediction += (
                self.learning_rate
                *
                residual_prediction
            )

            # 保存弱学习器
            self.estimators_.append(
                tree
            )

            # 记录每轮训练MSE
            mse = np.mean(
                (
                    y - current_prediction
                ) ** 2
            )

            self.train_mse_history_.append(
                float(mse)
            )

        return self

    # --------------------------------------------------------
    # 模型预测
    # --------------------------------------------------------

    def predict(self, X):

        check_is_fitted(
            self,
            [
                "estimators_",
                "init_prediction_"
            ]
        )

        X = convert_to_dense(X)

        X = check_array(
            X,
            accept_sparse=False,
            dtype=np.float64
        )

        if X.shape[1] != self.n_features_in_:

            raise ValueError(
                "预测数据的特征数量与训练数据不一致。"
            )

        # 初始化预测值
        prediction = np.full(
            shape=X.shape[0],
            fill_value=self.init_prediction_,
            dtype=float
        )

        # 累加每一轮弱学习器预测
        for tree in self.estimators_:

            prediction += (
                self.learning_rate
                *
                tree.predict(X)
            )

        return prediction


# ============================================================
# 四、构建集成模型
# ============================================================

def build_ensemble_models(
    random_state=42
):
    """
    构建两种自定义集成模型。
    """

    models = {

        "Manual_Bagging": ManualBaggingRegressor(
            n_estimators=20,
            max_samples=0.8,
            max_features=0.2,
            max_depth=4,
            min_samples_leaf=3,
            random_state=random_state
        ),

        "Manual_Boosting": ManualGradientBoostingRegressor(
            n_estimators=20,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=5,
            random_state=random_state
        )

    }

    return models


# ============================================================
# 五、查看 Boosting 每轮训练情况
# ============================================================

def show_boosting_history(model):
    """
    输出 Boosting 每一轮训练MSE。

    可用于观察：
        - 训练误差是否下降
        - 模型是否逐步收敛
        - 是否存在过拟合风险
    """

    if not hasattr(
        model,
        "train_mse_history_"
    ):

        raise ValueError(
            "模型尚未训练，无法查看训练历史。"
        )

    print("\n========== Boosting 训练过程 ==========")

    for index, mse in enumerate(
        model.train_mse_history_,
        start=1
    ):

        print(
            f"第 {index:02d} 轮："
            f"训练 MSE = {mse:.8f}"
        )


# ============================================================
# 六、独立测试
# ============================================================

if __name__ == "__main__":

    from sklearn.datasets import make_regression

    from sklearn.metrics import mean_squared_error

    X_demo, y_demo = make_regression(
        n_samples=200,
        n_features=30,
        noise=10,
        random_state=42
    )

    print("\n========== Bagging 独立测试 ==========")

    bagging = ManualBaggingRegressor(
        n_estimators=10,
        max_samples=0.8,
        max_features=0.5,
        max_depth=4,
        random_state=42
    )

    bagging.fit(
        X_demo,
        y_demo
    )

    bagging_predictions = bagging.predict(
        X_demo
    )

    print(
        "Bagging 训练集 MSE：",
        mean_squared_error(
            y_demo,
            bagging_predictions
        )
    )

    print("\n========== Boosting 独立测试 ==========")

    boosting = ManualGradientBoostingRegressor(
        n_estimators=10,
        learning_rate=0.05,
        max_depth=2,
        random_state=42
    )

    boosting.fit(
        X_demo,
        y_demo
    )

    boosting_predictions = boosting.predict(
        X_demo
    )

    print(
        "Boosting 训练集 MSE：",
        mean_squared_error(
            y_demo,
            boosting_predictions
        )
    )

    show_boosting_history(
        boosting
    )

    print("\n集成学习模块独立测试完成。")
