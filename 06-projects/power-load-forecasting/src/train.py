"""训练电力负荷预测模型（XGBoost 回归）。"""
import sys
from pathlib import Path

# 保证从任意目录运行都能导入 utils 包
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib

matplotlib.use("Agg")  # 无界面环境也能保存图片
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
)
from xgboost import XGBRegressor

from utils.common import FIG_DIR, MODEL_DIR, build_features, load_data
from utils.log import get_logger

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    logger = get_logger("train")

    # 1. 加载数据
    data = load_data("train.csv")
    logger.info(f"训练数据形状：{data.shape}，时间范围：{data['time'].min()} ~ {data['time'].max()}")

    # 2. 特征工程
    feature_data, feature_cols = build_features(data)
    logger.info(f"特征工程后形状：{feature_data.shape}，特征数：{len(feature_cols)}")

    # 3. 按时间顺序划分训练集、验证集（前 80% 训练，后 20% 验证）
    split_index = int(len(feature_data) * 0.8)
    train_df = feature_data.iloc[:split_index]
    valid_df = feature_data.iloc[split_index:]

    # 4. 训练模型
    model = XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=23,
        n_jobs=-1,
        objective="reg:squarederror",
    )
    model.fit(train_df[feature_cols], train_df["power_load"])
    logger.info("模型训练完成")

    # 5. 验证集评估
    pred = model.predict(valid_df[feature_cols])
    rmse = root_mean_squared_error(valid_df["power_load"], pred)
    mae = mean_absolute_error(valid_df["power_load"], pred)
    mape = mean_absolute_percentage_error(valid_df["power_load"], pred)
    logger.info(f"验证集 RMSE={rmse:.4f}，MAE={mae:.4f}，MAPE={mape:.4%}")

    # 6. 保存模型（模型 + 特征列名）
    model_path = MODEL_DIR / "power_load_xgb.pkl"
    joblib.dump({"model": model, "features": feature_cols}, model_path)
    logger.info(f"模型已保存到：{model_path}")

    # 7. 真实负荷 vs 预测负荷
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(valid_df["time"], valid_df["power_load"], label="真实负荷", linewidth=1)
    ax.plot(valid_df["time"], pred, label="预测负荷", linewidth=1, alpha=0.8)
    ax.set_title("验证集：真实负荷与预测负荷")
    ax.set_xlabel("时间")
    ax.set_ylabel("负荷")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig_path = FIG_DIR / "validation_prediction.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"验证集对比图已保存到：{fig_path}")


if __name__ == "__main__":
    main()
