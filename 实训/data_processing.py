
"""
TFT-LCD 智能制造质量预测
模块一：数据读取、数据检查、数据预处理

主要功能：
1. 读取训练集和测试集
2. 检查数据基本情况
3. 检查缺失值、重复ID、异常值
4. 拆分特征与目标变量
5. 构建高维数据预处理器
6. 读取并对齐测试集答案

重要原则：
- 不删除重复ID
- 不使用测试集答案参与训练
- 预处理参数只从训练数据中学习
- 测试集特征严格按照训练集列顺序对齐
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# 一、路径配置
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

TRAIN_PATH = DATA_DIR / "训练集.xlsx"

TEST_PATH = DATA_DIR / "测试集.xlsx"

ANSWER_PATH = DATA_DIR / "测试集_答案.csv"


# ============================================================
# 二、数据读取
# ============================================================

def load_data():
    """
    读取训练集和测试集。

    返回：
        train_df：训练集
        test_df：测试集
    """

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"找不到训练集文件：{TRAIN_PATH}"
        )

    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"找不到测试集文件：{TEST_PATH}"
        )

    train_df = pd.read_excel(
        TRAIN_PATH
    )

    test_df = pd.read_excel(
        TEST_PATH
    )

    if train_df.empty:
        raise ValueError("训练集为空。")

    if test_df.empty:
        raise ValueError("测试集为空。")

    if train_df.shape[1] < 3:
        raise ValueError(
            "训练集字段数量不足，至少需要ID、特征和目标变量。"
        )

    if test_df.shape[1] != train_df.shape[1] - 1:
        raise ValueError(
            "训练集与测试集字段数量不匹配。"
            "请检查测试集是否缺少目标变量列。"
        )

    print("=" * 60)
    print("数据读取完成")
    print(f"训练集形状：{train_df.shape}")
    print(f"测试集形状：{test_df.shape}")
    print("=" * 60)

    return train_df, test_df


# ============================================================
# 三、数据基本情况检查
# ============================================================

def data_overview(train_df, test_df):
    """
    输出数据集基本情况。

    检查：
    - 样本数
    - 字段数
    - 重复ID
    - 缺失值
    - 全空字段
    - 目标变量
    - 特征类型
    """

    print("\n========== 训练集数据概况 ==========")

    print(f"样本数量：{train_df.shape[0]}")
    print(f"字段数量：{train_df.shape[1]}")

    print("\n========== 测试集数据概况 ==========")

    print(f"样本数量：{test_df.shape[0]}")
    print(f"字段数量：{test_df.shape[1]}")

    # --------------------------------------------------------
    # ID检查
    # --------------------------------------------------------

    train_id = train_df.iloc[:, 0]

    test_id = test_df.iloc[:, 0]

    print("\n========== ID 检查 ==========")

    print(
        f"训练集重复 ID 数量："
        f"{train_id.duplicated().sum()}"
    )

    print(
        f"测试集重复 ID 数量："
        f"{test_id.duplicated().sum()}"
    )

    # 不删除重复ID
    # 重复ID可能对应不同生产记录

    # --------------------------------------------------------
    # 缺失值检查
    # --------------------------------------------------------

    print("\n========== 缺失值统计 ==========")

    train_missing = train_df.isna().sum().sum()

    test_missing = test_df.isna().sum().sum()

    train_all_missing = (
        train_df.isna().all().sum()
    )

    test_all_missing = (
        test_df.isna().all().sum()
    )

    train_missing_rate = (
        train_df.isna().sum().sum()
        /
        train_df.size
    )

    test_missing_rate = (
        test_df.isna().sum().sum()
        /
        test_df.size
    )

    print(
        f"训练集缺失单元格数量：{train_missing}"
    )

    print(
        f"测试集缺失单元格数量：{test_missing}"
    )

    print(
        f"训练集全空字段数量：{train_all_missing}"
    )

    print(
        f"测试集全空字段数量：{test_all_missing}"
    )

    print(
        f"训练集整体缺失率：{train_missing_rate:.2%}"
    )

    print(
        f"测试集整体缺失率：{test_missing_rate:.2%}"
    )

    # --------------------------------------------------------
    # 目标变量检查
    # --------------------------------------------------------

    target_name = train_df.columns[-1]

    target = pd.to_numeric(
        train_df.iloc[:, -1],
        errors="coerce"
    )

    print("\n========== 目标变量检查 ==========")

    print(f"目标变量名称：{target_name}")

    print(
        f"目标变量缺失数量：{target.isna().sum()}"
    )

    if target.isna().any():

        raise ValueError(
            "训练集目标变量存在缺失或非数值数据，"
            "请先检查训练集最后一列。"
        )

    print(
        f"目标变量均值：{target.mean():.6f}"
    )

    print(
        f"目标变量标准差：{target.std():.6f}"
    )

    print(
        f"目标变量最小值：{target.min():.6f}"
    )

    print(
        f"目标变量最大值：{target.max():.6f}"
    )

    # --------------------------------------------------------
    # 特征类型统计
    # --------------------------------------------------------

    X = train_df.iloc[:, 1:-1]

    numeric_count = len(
        X.select_dtypes(
            include=["number"]
        ).columns
    )

    categorical_count = len(
        X.select_dtypes(
            exclude=["number"]
        ).columns
    )

    print("\n========== 特征类型统计 ==========")

    print(
        f"数值型特征数量：{numeric_count}"
    )

    print(
        f"非数值型特征数量：{categorical_count}"
    )

    print("\n数据检查完成。")


# ============================================================
# 四、特征与目标变量拆分
# ============================================================

def split_features_target(
    train_df,
    test_df
):
    """
    按照数据格式拆分：

    第一列：ID
    最后一列：目标变量 Value
    中间列：特征变量

    测试集最后一列为待预测目标列。

    返回：
        X_train
        y_train
        X_test
        train_ids
        test_ids
    """

    train_ids = train_df.iloc[:, 0].copy()

    test_ids = test_df.iloc[:, 0].copy()

    y_train = pd.to_numeric(
        train_df.iloc[:, -1],
        errors="coerce"
    )

    X_train = train_df.iloc[:, 1:-1].copy()

    X_test = test_df.iloc[:, 1:].copy()

    # --------------------------------------------------------
    # 检查目标变量
    # --------------------------------------------------------

    if y_train.isna().any():

        raise ValueError(
            "目标变量存在缺失或非数值数据。"
        )

    # --------------------------------------------------------
    # 检查重复列名
    # --------------------------------------------------------

    if X_train.columns.duplicated().any():

        duplicate_columns = (
            X_train.columns[
                X_train.columns.duplicated()
            ].tolist()
        )

        raise ValueError(
            f"训练集存在重复特征列名：{duplicate_columns[:10]}"
        )

    if X_test.columns.duplicated().any():

        raise ValueError(
            "测试集存在重复特征列名。"
        )

    # --------------------------------------------------------
    # 检查特征一致性
    # --------------------------------------------------------

    if list(X_train.columns) != list(X_test.columns):

        raise ValueError(
            "训练集和测试集的特征列名或顺序不一致。"
            "请检查两个Excel文件。"
        )

    # --------------------------------------------------------
    # 数值目标变量转换
    # --------------------------------------------------------

    y_train = y_train.astype(float)

    print("\n========== 特征拆分完成 ==========")

    print(
        f"训练样本数：{len(X_train)}"
    )

    print(
        f"测试样本数：{len(X_test)}"
    )

    print(
        f"特征数量：{X_train.shape[1]}"
    )

    print(
        f"目标变量：{train_df.columns[-1]}"
    )

    return (
        X_train,
        y_train,
        X_test,
        train_ids,
        test_ids
    )


# ============================================================
# 五、高维数值特征预处理器
# ============================================================

class NumericPreprocessor(
    BaseEstimator,
    TransformerMixin
):
    """
    高维数值特征预处理器。

    处理步骤：

    1. 将正负无穷值转换为缺失值
    2. 删除全空特征
    3. 使用中位数填补缺失值
    4. 使用分位数截尾处理异常值
    5. 删除常数特征
    6. 标准化

    所有统计参数只通过 fit 阶段学习。

    因此放入 Pipeline 后，
    可以避免交叉验证中的数据泄漏。
    """

    def __init__(
        self,
        lower_quantile=1,
        upper_quantile=99
    ):

        self.lower_quantile = lower_quantile

        self.upper_quantile = upper_quantile

    @staticmethod
    def _to_array(X):
        """
        转换为浮点数组。
        """

        if hasattr(X, "to_numpy"):

            X = X.to_numpy()

        X = np.asarray(
            X,
            dtype=np.float64
        ).copy()

        X[~np.isfinite(X)] = np.nan

        return X

    def fit(
        self,
        X,
        y=None
    ):

        X = self._to_array(X)

        # ----------------------------------------------------
        # 1. 删除全空特征
        # ----------------------------------------------------

        self.valid_columns_ = ~np.all(
            np.isnan(X),
            axis=0
        )

        if not np.any(self.valid_columns_):

            raise ValueError(
                "所有数值特征均为空，无法进行训练。"
            )

        X = X[:, self.valid_columns_]

        # ----------------------------------------------------
        # 2. 计算中位数
        # ----------------------------------------------------

        self.medians_ = np.nanmedian(
            X,
            axis=0
        )

        # ----------------------------------------------------
        # 3. 计算分位数截尾边界
        # ----------------------------------------------------

        self.lower_bounds_ = np.nanpercentile(
            X,
            self.lower_quantile,
            axis=0
        )

        self.upper_bounds_ = np.nanpercentile(
            X,
            self.upper_quantile,
            axis=0
        )

        # ----------------------------------------------------
        # 4. 截尾
        # ----------------------------------------------------

        X = np.clip(
            X,
            self.lower_bounds_,
            self.upper_bounds_
        )

        # ----------------------------------------------------
        # 5. 缺失值填补
        # ----------------------------------------------------

        missing_mask = np.isnan(X)

        if missing_mask.any():

            median_matrix = np.broadcast_to(
                self.medians_,
                X.shape
            )

            X[missing_mask] = (
                median_matrix[missing_mask]
            )

        # ----------------------------------------------------
        # 6. 计算标准化参数
        # ----------------------------------------------------

        self.mean_ = np.mean(
            X,
            axis=0
        )

        self.scale_ = np.std(
            X,
            axis=0
        )

        # ----------------------------------------------------
        # 7. 删除常数列
        # ----------------------------------------------------

        self.keep_columns_ = (
            self.scale_ > 1e-12
        )

        if not np.any(self.keep_columns_):

            raise ValueError(
                "所有数值特征均为常数，无法训练模型。"
            )

        self.mean_ = (
            self.mean_[self.keep_columns_]
        )

        self.scale_ = (
            self.scale_[self.keep_columns_]
        )

        return self

    def transform(self, X):

        X = self._to_array(X)

        # 保留训练阶段的有效列
        X = X[:, self.valid_columns_]

        # 使用训练阶段的分位数边界
        X = np.clip(
            X,
            self.lower_bounds_,
            self.upper_bounds_
        )

        # 使用训练阶段的中位数
        missing_mask = np.isnan(X)

        if missing_mask.any():

            median_matrix = np.broadcast_to(
                self.medians_,
                X.shape
            )

            X[missing_mask] = (
                median_matrix[missing_mask]
            )

        # 删除训练阶段识别出的常数列
        X = X[:, self.keep_columns_]

        # 标准化
        X = (
            X - self.mean_
        ) / self.scale_

        return X


# ============================================================
# 六、构建完整预处理流程
# ============================================================

def build_preprocessor(X):
    """
    构建 ColumnTransformer。

    数值特征：
        全空列删除
        缺失值填补
        异常值截尾
        常数列删除
        标准化

    类别特征：
        缺失值填补
        One-Hot 编码
        未知类别忽略

    返回：
        preprocessor
    """

    numeric_features = (
        X.select_dtypes(
            include=["number"]
        ).columns.tolist()
    )

    categorical_features = (
        X.select_dtypes(
            exclude=["number"]
        ).columns.tolist()
    )

    # --------------------------------------------------------
    # 数值特征处理
    # --------------------------------------------------------

    numeric_pipeline = Pipeline(
        steps=[
            (
                "numeric_preprocessor",
                NumericPreprocessor(
                    lower_quantile=1,
                    upper_quantile=99
                )
            )
        ]
    )

    # --------------------------------------------------------
    # 类别特征处理
    # --------------------------------------------------------

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="__MISSING__"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    transformers = []

    if numeric_features:

        transformers.append(
            (
                "num",
                numeric_pipeline,
                numeric_features
            )
        )

    if categorical_features:

        transformers.append(
            (
                "cat",
                categorical_pipeline,
                categorical_features
            )
        )

    if not transformers:

        raise ValueError(
            "没有可用于建模的特征。"
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0
    )

    print("\n========== 预处理器构建完成 ==========")

    print(
        f"数值型特征：{len(numeric_features)}"
    )

    print(
        f"类别型特征：{len(categorical_features)}"
    )

    print(
        "数值处理：缺失填补、异常值截尾、常数列删除、标准化"
    )

    print(
        "类别处理：缺失填补、One-Hot 编码"
    )

    return preprocessor


# ============================================================
# 七、读取测试集答案
# ============================================================

def load_test_answers():
    """
    读取测试集答案CSV。

    文件格式：
        第一列 ID
        第二列 Value

    注意：
        答案文件没有表头。
        只有最终模型确定后才允许调用。
    """

    if not ANSWER_PATH.exists():

        print(
            "\n未找到测试集答案文件，"
            "本次只保存预测结果，不计算测试集误差。"
        )

        return None

    answers = pd.read_csv(
        ANSWER_PATH,
        header=None,
        names=["ID", "Value"],
        encoding="utf-8"
    )

    if answers.shape[1] != 2:

        raise ValueError(
            "测试集答案文件格式错误，"
            "应包含ID和Value两列。"
        )

    if answers["Value"].isna().any():

        raise ValueError(
            "测试集答案存在缺失值。"
        )

    answers["Value"] = pd.to_numeric(
        answers["Value"],
        errors="coerce"
    )

    if answers["Value"].isna().any():

        raise ValueError(
            "测试集答案Value列包含非数值数据。"
        )

    print("\n测试集答案读取完成。")

    print(
        f"答案样本数：{len(answers)}"
    )

    return answers


# ============================================================
# 八、测试集答案与ID对齐
# ============================================================

def align_test_answers(
    test_ids,
    answers
):
    """
    将测试集答案与测试集ID对齐。

    处理重复ID的方法：

    如果ID顺序完全一致：
        直接按照原始行顺序返回。

    如果ID顺序不同：
        使用 ID + 出现次序进行匹配。

    不直接使用普通 merge，
    避免重复ID产生笛卡尔积。
    """

    test_ids = pd.Series(
        test_ids
    ).reset_index(drop=True)

    answers = answers.copy().reset_index(
        drop=True
    )

    answer_ids = answers["ID"]

    # --------------------------------------------------------
    # 检查数量
    # --------------------------------------------------------

    if len(test_ids) != len(answers):

        raise ValueError(
            "测试集与答案文件的样本数量不一致。"
        )

    # --------------------------------------------------------
    # 如果ID顺序相同，直接按行匹配
    # --------------------------------------------------------

    if test_ids.equals(
        answer_ids.reset_index(drop=True)
    ):

        return answers["Value"].to_numpy(
            dtype=float
        )

    # --------------------------------------------------------
    # 使用ID和出现次序进行匹配
    # --------------------------------------------------------

    test_frame = pd.DataFrame({
        "ID": test_ids
    })

    answer_frame = answers[
        ["ID", "Value"]
    ].copy()

    test_frame["_order"] = (
        test_frame.groupby(
            "ID",
            dropna=False
        ).cumcount()
    )

    answer_frame["_order"] = (
        answer_frame.groupby(
            "ID",
            dropna=False
        ).cumcount()
    )

    merged = test_frame.merge(
        answer_frame,
        on=["ID", "_order"],
        how="left",
        validate="one_to_one",
        sort=False
    )

    if merged["Value"].isna().any():

        raise ValueError(
            "测试集ID与答案文件无法完整匹配。"
        )

    return merged["Value"].to_numpy(
        dtype=float
    )


# ============================================================
# 九、独立测试
# ============================================================

if __name__ == "__main__":

    train_df, test_df = load_data()

    data_overview(
        train_df,
        test_df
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

    preprocessor = build_preprocessor(
        X_train
    )

    print("\n数据处理模块检查完成。")
