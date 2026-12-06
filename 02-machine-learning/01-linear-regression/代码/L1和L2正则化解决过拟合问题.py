from sklearn.linear_model import SGDRegressor
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Lasso
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge,RidgeCV
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False 
def dm01_under_fitting():
    #1.准备数据
    np.random.seed(23)
    x=np.random.uniform(-3,3,size=100)
    #参1平均值 参2标准差 参3生成个数
    y=0.5 * x ** 2+x+2+np.random.normal(0,1,100)
    #print(f'特征(x):{x_old}')
    #print(f'标签(y):{y}')
    #2.数据预处理
    X=x.reshape(-1,1).copy()
    #3.特征工程
    #4.模型训练
    estimator=LinearRegression(fit_intercept=True)
    estimator.fit(X,y)
    #5.模型预测
    #6.模型评估
    print(f'权重：{estimator.coef_}')
    print(f'偏置：{estimator.intercept_}')
    #绘图
    w=estimator.coef_
    b=estimator.intercept_
    plt.scatter(x,y)
    x_line=np.linspace(-3,3,100)
    y_line=w*x_line+b
    plt.plot(x_line,y_line,color='red',label=f'y={w}x+{b}')
    plt.title('散点图＋线性回归线')
    plt.legend()
    plt.xlabel('x')
    plt.ylabel('y')
    plt.tight_layout()
    plt.show()

def dm02_just_fitting():
    #1.准备数据
    np.random.seed(23)
    x=np.random.uniform(-3,3,size=100)
    x2=x**2
    #增加特征列增加模型复杂度
    #参1平均值 参2标准差 参3生成个数
    y=0.5 * x ** 2+x+2+np.random.normal(0,1,100)
    #2.数据预处理
    X=np.column_stack([x,x2])#该函数用于把多个单行数组拼接成一个多列数组
                             #hstack用于横向拼接两个列数组
    #3.特征工程
    #4.模型训练
    estimator=LinearRegression(fit_intercept=True)
    estimator.fit(X,y)
    #5.模型预测
    #6.模型评估
    print(f'权重：{estimator.coef_}')
    print(f'偏置：{estimator.intercept_}')
    #绘图
    w=estimator.coef_
    b=estimator.intercept_
    plt.scatter(x,y)
    x_line=np.linspace(-3,3,100)
    y_line=w[0]*x_line+w[1]*(x_line**2)+b
    plt.plot(x_line,y_line,color='red',label=f'y={w[0]}x+{w[1]}*x**2+{b}')
    plt.title('散点图＋线性回归线')
    plt.legend()
    plt.xlabel('x')
    plt.ylabel('y')
    plt.tight_layout()
    plt.show()

def dm03_over_fitting():
    #1.准备数据
        np.random.seed(23)
        x1=np.random.uniform(-3,3,size=100)
        #增加特征列增加模型复杂度
        #参1平均值 参2标准差 参3生成个数
        y=0.5 * x1 ** 2+x1+2+np.random.normal(0,1,100)
        #2.数据预处理
        X=x1.reshape(-1,1)
        X=np.hstack([X,X**2,X**3,X**4,X**5,X**6,X**7,X**8,X**9,X**10])
        #3.特征工程
        #4.模型训练
        estimator=LinearRegression(fit_intercept=True)
        estimator.fit(X,y)
        #5.模型预测
        y_pre=estimator.predict(X)
        #6.模型评估
        print(f'权重：{estimator.coef_}')
        print(f'偏置：{estimator.intercept_}')
        #绘图
        w=estimator.coef_
        b=estimator.intercept_
        plt.scatter(x1,y)
        plt.plot(np.sort(x1),y_pre[np.argsort(x1)],color='red')
        #这个是按点连接出的线，按照传入顺序连接，因此需要对x排序，然后y要找对应的x，因此y的下标去的是对x排序后的原下标
        plt.title('散点图＋线性回归线')
        plt.legend()
        plt.xlabel('x')
        plt.ylabel('y')
        plt.tight_layout()
        plt.show()
def dm04_Lasso():
    np.random.seed(20)
    x=np.random.uniform(-3,3,100)
    y=0.5*x**2+x+2+np.random.normal(0,1,100)
    X=x.reshape(-1,1)
    X=np.hstack([X,X**2,X**3,X**4,X**5,X**6,X**7,X**8,X**9,X**10])
    estimator=Lasso(fit_intercept=True,alpha=0.1)
    estimator.fit(X,y)
    y_pre=estimator.predict(X)
    print(f'权重{estimator.coef_}')
    print(f'偏置{estimator.intercept_}')

    fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(10, 4))
    axs[0].scatter(x,y)
    axs[0].plot(np.sort(x),y_pre[np.argsort(x)],color='red')
    axs[0].set_title('L1散点图＋线性回归线')
    axs[0].legend()
    axs[0].set_xlabel('x')
    axs[0].set_ylabel('y')

    estimator2=Ridge(fit_intercept=True,alpha=0.01)
    estimator2.fit(X,y)
    y_pre2=estimator2.predict(X)
    print(f'权重{estimator2.coef_}')
    print(f'偏置{estimator2.intercept_}')
    axs[1].scatter(x,y)
    axs[1].plot(np.sort(x),y_pre2[np.argsort(x)],color='red')
    axs[1].set_title('L2散点图＋线性回归线')
    axs[1].legend()
    axs[1].set_xlabel('x')
    axs[1].set_ylabel('y')
    plt.tight_layout()
    plt.show()

if __name__=='__main__':
    dm04_Lasso()