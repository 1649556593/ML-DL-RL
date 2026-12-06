"""使用训练好的模型对 test.csv 做预测并评估。"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
)

from utils.common import FIG_DIR, MODEL_DIR, build_features, load_data
from utils.log import get_logger

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    logger = get_logger("predict")

    # 1. 加载模型
    model_path = MODEL_DIR / "power_load_xgb.pkl"
    bundle = joblib.load(model_path)
    model, feature_cols = bundle["model"], bundle["features"]
    logger.info(f"已加载模型：{model_path}")

    # 2. 加载测试数据并构造与训练时一致的特征
    data = load_data("test.csv")
    feature_data, _ = build_features(data)
    logger.info(f"测试数据形状：{feature_data.shape}")

    # 3. 预测与评估
    x_test = feature_data[feature_cols]
    y_test = feature_data["power_load"]
    pred = model.predict(x_test)

    rmse = root_mean_squared_error(y_test, pred)
    mae = mean_absolute_error(y_test, pred)
    mape = mean_absolute_percentage_error(y_test, pred)
    logger.info(f"测试集 RMSE={rmse:.4f}，MAE={mae:.4f}，MAPE={mape:.4%}")

    result = feature_data[["time", "power_load"]].copy()
    result["prediction"] = pred
    print(result.head(10).to_string(index=False))

    # 4. 真实负荷 vs 预测负荷
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(result["time"], result["power_load"], label="真实负荷", linewidth=1)
    ax.plot(result["time"], result["prediction"], label="预测负荷", linewidth=1, alpha=0.8)
    ax.set_title("测试集：真实负荷与预测负荷")
    ax.set_xlabel("时间")
    ax.set_ylabel("负荷")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig_path = FIG_DIR / "test_prediction.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"测试集对比图已保存到：{fig_path}")


if __name__ == "__main__":
    main()
