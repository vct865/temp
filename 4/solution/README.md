# TFT-LCD 智能制造质量预测

本目录以仓库中的实际数据文件为准：

- `../训练集.xlsx`：800 行、5954 列；`ID` 为标识，`Value` 为回归目标，5952 个候选特征。
- `../测试集.xlsx`：300 行、5953 列；不含目标列。
- `../测试集_答案.csv`：仅用于最终离线评估，不得参与训练、特征筛选或调参。

## 当前进度

1. 数据结构与质量审计。
2. Ridge 回归基线：预处理、方差筛选、单变量特征筛选和模型拟合全部封装在 Pipeline 内，交叉验证时避免预处理泄漏。
3. 后续加入可检查内部实现的 Bagging 与手动残差迭代 Boosting。

## 运行

```bash
pip install -r requirements.txt
python data_audit.py
python baseline.py
```

脚本默认从本目录的上一级目录读取原始 Excel。运行结果写入 `outputs/`，不会修改原始数据。
