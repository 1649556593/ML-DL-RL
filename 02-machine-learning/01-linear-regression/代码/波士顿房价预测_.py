# 正规方程法
from pathlib import Path
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_squared_error
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

#数据提取
raw_df = pd.read_csv(Path(__file__).with_name("boston_raw.txt"), sep=r"\s+", header=None)
data = raw_df.iloc[:, :13].to_numpy(dtype=float)
target = raw_df.iloc[:, 13].to_numpy(dtype=float)

def showdata_():
    print(f"特征:{data.shape}")
    print(f"标签:{target.shape}")
    print(f"特征数据:{data[:5]}")
    print(f"标签数据:{target[:5]}")
def train_model01():#正规方程
    #数据预处理
    x_train,x_test,y_train,y_test=train_test_split(data,target,test_size=0.2,random_state=23)
    #特征工程
    transfer=StandardScaler()
    x_train=transfer.fit_transform(x_train)
    x_test=transfer.transform(x_test)
    #模型训练
    estimator=LinearRegression(fit_intercept=True)#fit_inercept是否需要截距(Bias)默认是True
    estimator.fit(x_train,y_train)
    #打印模型算出的wb
    print(f'权重:{estimator.coef_}')
    print(f'偏置:{estimator.intercept_}')
    #模型预测
    y_pre=estimator.predict(x_test)
    print(f'预测结果为：{y_pre}')
    #模型评估
    #参1：测试集标签数据，参2：预测结果
    print(f'均方误差为MSE:{mean_squared_error(y_test,y_pre)}')
    print(f'均方根误差为RMSE:{root_mean_squared_error(y_test,y_pre)}')
    print(f'平均绝对误差为MAE:{mean_absolute_error(y_test,y_pre)}')
def train_model02():#随机梯度下降
    #数据预处理
    x_train,x_test,y_train,y_test=train_test_split(data,target,test_size=0.2,random_state=23)
    #特征工程
    transfer=StandardScaler()
    x_train=transfer.fit_transform(x_train)
    x_test=transfer.transform(x_test)
    #模型训练
    estimator=SGDRegressor(fit_intercept=True,learning_rate='constant',eta0=0.01)
    estimator.fit(x_train,y_train)
    #模型预测
    y_pre=estimator.predict(x_test)
    print(f'预测结果：{y_pre}')
    #模型评估
    print(f'均方误差MSE：{mean_squared_error(y_test,y_pre)}')
    print(f'均方根误差RMSE：{root_mean_squared_error(y_test,y_pre)}')
    print(f'均方误差MAE：{mean_absolute_error(y_test,y_pre)}')


if __name__=='__main__':
    #showdata_()
    #train_model01()
    train_model02()