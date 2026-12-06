# 电力负荷预测项目

基于历史电力负荷数据，训练 XGBoost 回归模型，实现「多变量单步」的电力负荷预测。

## 目录结构

```text
load_predict_project/
├── data/
│   ├── fig/              # 分析、预测结果图
│   ├── test.csv          # 测试集
│   └── train.csv         # 训练集
├── log/                  # 训练、预测日志
├── model/                # 保存的模型文件
├── src/
│   ├── predict.py        # 预测、评估
│   └── train.py          # 特征工程、训练、评估、保存模型
├── utils/
│   ├── __init__.py
│   ├── common.py         # 路径配置、数据读取、特征工程
│   └── log.py            # 日志工具
├── README.md
└── requirements.txt
```

## 数据说明

`data/train.csv`、`data/test.csv` 均只有两列：

| 列名 | 含义 |
| --- | --- |
| `time` | 时间（小时级） |
| `power_load` | 电力负荷 |

- `train.csv`：2013-09-02 ~ 2015-07-31，共 16752 条
- `test.csv`：2015-07-31 ~ 2015-08-31，共 768 条

## 特征工程

- 小时、月份 one-hot
- 前 1/2/3 小时负荷
- 昨天同一时刻负荷

## 运行

```bash
# 在当前项目目录下执行
python src/train.py
python src/predict.py
```

## 输出

- `model/power_load_xgb.pkl`：模型 + 特征列名
- `data/fig/validation_prediction.png`：验证集真实/预测对比
- `data/fig/test_prediction.png`：测试集真实/预测对比
- `log/train_*.log`、`log/predict_*.log`：运行日志
