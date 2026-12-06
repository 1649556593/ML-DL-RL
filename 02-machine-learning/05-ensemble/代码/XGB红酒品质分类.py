import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import xgboost as xgb

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR.parent / 'data' / '红酒品质分类.csv'


def dm01_load_data():
    """读取红酒数据，返回特征 x 和标签 y（quality 为 3~8）"""
    data = pd.read_csv(DATA_PATH)
    x = data.iloc[:, :-1]
    y = data.iloc[:, -1]
    return x, y


def dm02_train_model(x, y):
    """训练 XGBoost 多分类模型并评估"""
    # 1. 标签映射：3~8 -> 0~5（XGBoost 多分类要求标签从 0 开始且连续）
    classes = sorted(y.unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    idx_to_class = {i: c for c, i in class_to_idx.items()}
    y_mapped = y.map(class_to_idx)

    # 2. 划分训练集和测试集（分层抽样，保证各类别比例一致）
    x_train, x_test, y_train, y_test = train_test_split(
        x, y_mapped,
        test_size=0.2,
        random_state=23,
        stratify=y_mapped
    )

    # 3. 训练模型
    estimator = xgb.XGBClassifier(
        max_depth=5,
        n_estimators=100,
        learning_rate=0.1,
        random_state=23,
        objective='multi:softmax',   # 多分类
        num_class=len(classes),
        eval_metric='mlogloss'
    )
    estimator.fit(x_train, y_train)

    # 4. 预测与评估
    y_pre = estimator.predict(x_test)
    print(f'准确率：{accuracy_score(y_test, y_pre):.4f}')
    print('分类评估报告：')
    print(classification_report(
        y_test, y_pre,
        labels=list(range(len(classes))),
        target_names=[str(c) for c in classes],
        digits=4
    ))

    # 5. 把预测结果映射回原始品质分数（3~8），方便查看
    y_pre_origin = pd.Series(y_pre).map(idx_to_class)
    print('前 10 个预测值（原始分数）：', y_pre_origin.head(10).tolist())
    return estimator


if __name__ == '__main__':
    x, y = dm01_load_data()
    dm02_train_model(x, y)
