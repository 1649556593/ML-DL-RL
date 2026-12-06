# StudyNotes · 人工智能、深度学习与强化学习自学笔记与实战代码

本仓库记录个人在本科大一至大二阶段，除课内基础课程外，利用课余时间系统自学的 **Python 数据科学 → 机器学习 → 深度学习（PyTorch） → Transformer 底层架构 → 强化学习** 完整学习笔记、原理推导图解与实战代码。

> C++ 数据结构算法与 Linux / Git / MySQL 等计算机底层基础笔记已统一归档至独立仓库：[C-](https://github.com/1649556593/C-)。

---

## 核心亮点直达

| 主题 | 路径 | 核心内容 |
| :--- | :--- | :--- |
| **PyTorch 手写完整 Transformer** | [`04-transformer/`](./04-transformer/) | 逐模块独立实现 Embedding、Positional Encoding、Multi-Head Attention、Encoder、Decoder 及整体 `EncoderDecoder` 架构（`dm01`–`dm09`）与注意力机制笔记 |
| **CNN 手写数字识别实战** | [`06-projects/mnist-cnn-recognition/`](./06-projects/mnist-cnn-recognition/) | 基于 PyTorch 的端到端 CNN 识别工程，含灰度预处理、标准化持久化、训练曲线、网络结构图与误分类错误分析（详见子目录 17 KB 详细 README） |
| **XGBoost 电力负荷预测** | [`06-projects/power-load-forecasting/`](./06-projects/power-load-forecasting/) | 基于小时级历史时序数据的多变量单步电力负荷预测（滞后特征工程、时间顺序验证、RMSE/MAE/MAPE 评估与预测曲线可视化） |
| **强化学习理论与实践** | [`05-reinforcement-learning/`](./05-reinforcement-learning/) | MDP、价值函数、TD Learning / DQN 与 Policy Gradient 理论推导笔记 + Gymnasium（`CartPole-v1`）环境实践（DQN / PPO 复现持续更新中） |

---

## 仓库目录总览

```text
StudyNotes/
├── 01-python-data-science/          # Python 环境管理 + NumPy / Pandas / Matplotlib 实战 Notebook
├── 02-machine-learning/             # 传统机器学习全流程（笔记 + 图解 + Scikit-learn/XGBoost 代码）
│   ├── 00-overview/                 #   机器学习概论与算法选型路径
│   ├── 01-linear-regression/        #   线性回归、梯度下降、正规方程、L1/L2 正则化、波士顿房价
│   ├── 02-logistic-regression/      #   逻辑回归公式推导、混淆矩阵、ROC/AUC、电信客户流失与癌症预测
│   ├── 03-knn/                      #   KNN 分类/回归、归一化/标准化、网格搜索与交叉验证
│   ├── 04-decision-tree/            #   决策树、预/后剪枝、泰坦尼克号存活预测
│   ├── 05-ensemble/                 #   Bagging/Boosting、随机森林、GBDT、XGBoost
│   ├── 06-kmeans/                   #   KMeans 聚类与轮廓系数/SSE/CH 评估
│   └── 07-naive-bayes/              #   朴素贝叶斯商品评论情感分析
├── 03-deep-learning/                # PyTorch 与经典神经网络（笔记 + 配图 + 代码）
│   ├── 00-overview/                 #   深度学习知识地图、自动微分与反向传播
│   ├── 01-pytorch/                  #   PyTorch 张量、计算图与线性回归案例
│   ├── 02-ann/                      #   全连接网络、参数初始化、优化器、正则化、手机价格分类
│   ├── 03-cnn/                      #   卷积与池化原理、CIFAR-10 图像分类
│   └── 04-rnn-lstm-gru/             #   RNN/LSTM/GRU 序列建模、词嵌入与歌词生成器
├── 04-transformer/                  # 注意力机制笔记 + PyTorch 逐模块手写 Transformer 源码
├── 05-reinforcement-learning/       # 强化学习基础理论推导与 Gymnasium 环境实践
└── 06-projects/                     # 独立完整小项目
    ├── mnist-cnn-recognition/       #   PyTorch CNN 手写数字识别（含详尽实验报告与可视化图）
    └── power-load-forecasting/      #   XGBoost 时序电力负荷预测（含验证集/测试集预测对比图）
```

---

## 环境配置与大数据集说明

```bash
pip install -r requirements.txt
```

为保持仓库轻量，大体积原始数据集与训练权重（`*.pth` / `*.pkl`）已通过 `.gitignore` 排除：
* **MNIST 数据集**：请将 `MNIST.csv`（Kaggle Digit Recognizer）放置于 `06-projects/mnist-cnn-recognition/data/MNIST.csv` 后运行 `src/CNN手写数字识别.py`。
* **CIFAR-10 数据集**：运行 `03-deep-learning/03-cnn/代码/CIFAR10.py` 时将 `download=True` 即可自动下载。
* **电力负荷预测**：数据已内置（385 KB），在 `06-projects/power-load-forecasting/` 下依次运行 `python src/train.py` 与 `python src/predict.py` 即可完整复现。
