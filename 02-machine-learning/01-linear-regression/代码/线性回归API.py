from sklearn.linear_model import LinearRegression
def train_model():
    #1.准备数据
    x_train=[[160],[166],[172],[174],[180]]
    y_train=[56.3,60.6,65.1,68.5,72.3]
    x_test=[[176]]
    #2.数据预处理
    #3.特征工程
    #4.模型训练
    estimator=LinearRegression()
    estimator.fit(x_train,y_train)
    print(f'权重:{estimator.coef_}')
    print(f'偏置:{estimator.intercept_}')
    #5.模型评估

    #6.模型预测
    y_pre=estimator.predict(x_test)
    print(f'预测值为:{y_pre}')


if __name__=="__main__":
    train_model()
