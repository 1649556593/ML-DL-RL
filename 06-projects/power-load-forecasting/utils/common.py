"""项目公共配置与数据处理工具。"""
from pathlib import Path

import pandas as pd

# 项目根目录（utils 的上一级）
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FIG_DIR = DATA_DIR / "fig"
LOG_DIR = PROJECT_ROOT / "log"
MODEL_DIR = PROJECT_ROOT / "model"

# 固定的小时、月份取值，保证训练集和测试集生成同样的 one-hot 列
HOURS = list(range(24))
MONTHS = list(range(1, 13))


def load_data(file_name: str) -> pd.DataFrame:
    """读取 data 目录下的负荷数据，并做时间格式化、排序、去重。"""
    data = pd.read_csv(DATA_DIR / file_name)
    data["time"] = pd.to_datetime(data["time"])
    data = data.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    return data


def build_features(data: pd.DataFrame):
    """
    特征工程：
    1. 小时、月份 one-hot
    2. 前 1/2/3 小时负荷
    3. 昨天同一时刻负荷
    返回：特征数据、特征列名列表
    """
    df = data.copy()
    df["hour"] = pd.Categorical(df["time"].dt.hour, categories=HOURS)
    df["month"] = pd.Categorical(df["time"].dt.month, categories=MONTHS)

    dummies = pd.get_dummies(df[["hour", "month"]], prefix=["hour", "month"])
    df = pd.concat([df, dummies], axis=1)

    for lag in (1, 2, 3):
        df[f"lag{lag}"] = df["power_load"].shift(lag)
    df["yesterday_load"] = df["power_load"].shift(24)

    df = df.dropna().reset_index(drop=True)
    feature_cols = list(dummies.columns) + ["lag1", "lag2", "lag3", "yesterday_load"]
    return df, feature_cols
