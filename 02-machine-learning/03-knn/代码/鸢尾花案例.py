"""
1.加载数据
2.数据预处理
3.特征工程
4.模型训练
5.模型评估
6.模型预测
"""
from sklearn.datasets import load_iris
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split #分割训练集与测试集
from sklearn.preprocessing import StandardScaler     #数据标准化
from sklearn.neighbors import KNeighborsClassifier   #KNN算法
from sklearn.metrics import accuracy_score           #模型评估，计算模型预测准确率
#1.定义函数，加载鸢尾花数据集并查看数据集
def dm01_loadiris():
    iris_data=load_iris()
    """
    print(f'数据集：\n{iris_data}')
    print(f'数据集类型:{type(iris_data)}')
    print(f'数据集所有的键:{iris_data.keys()}')
    print(f'具体数字\n{iris_data.data[:5]}')
    print(f'具体标签\n{iris_data.target[:5]}')
    print(f'特征名称\n{iris_data.feature_names}')
    """

#2.定义函数绘制数据集散点图
def dm02_showiris():
    iris_data=load_iris()
    #把数据集封装成dataframe
    iris_df=pd.DataFrame(iris_data.data,columns=iris_data.feature_names)
    #给df对象新增一列标签列
    iris_df['label']=iris_data.target
    print(iris_df)
    """
    #通过seaborn绘制数据散点图
    #参1：数据，参2：x轴，参3：y轴，参4：分类标签，参5：是否画出拟合线
    sns.lmplot(data=iris_df,x='sepal length (cm)',y='sepal width (cm)',hue='label',fit_reg=True)
    #设置标题，显示
    plt.title('sepal data')
    plt.tight_layout()
    plt.show()
    """

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    sns.scatterplot(data=iris_df, x='sepal length (cm)', y='sepal width (cm)',hue='label', ax=ax1)
    ax1.set_title('sepal data')
    sns.scatterplot(data=iris_df, x='petal length (cm)', y='petal width (cm)',hue='label', ax=ax2)
    ax2.set_title('petal data')

    plt.tight_layout()
    plt.show()

#3.定义函数，切分训练集和测试机
def dm03_split_train_test():
    #1.数据加载
    iris_data=load_iris()
    #2.数据预处理
    #参1特征数据，参2标签数据，参3测试集比例，参4：随机种子，返回值：训练集特征，测试集特征，训练集标签，测试集标签
    x_train,x_test,y_train,y_test=train_test_split(iris_data.data,iris_data.target,test_size=0.2,random_state=30)
    #3.打印切割后的结果
    print(f'训练集的特征：{x_train},个数：{len(x_train)}')
    print(f'训练集的标签：{y_train},个数：{len(y_train)}')
    print(f'测试集的标签：{x_test},个数：{len(x_test)}')
    print(f'训练集的标签：{y_test},个数：{len(y_test)}')
#4.定义函数实现鸢尾花完整案例
#加载数据-》数据预处理-》特征工程-》训练模型-》模型评估-》模型预测
def dm04_模型训练():
    #加载数据
    my_dataset=load_iris()
    #数据预处理（数据标准化）
    x_train,x_test,y_train,y_test=train_test_split(my_dataset.data,my_dataset.target,test_size=0.2,random_state=30)
    #特征工程：特征预处理
    transfer=StandardScaler()
    #fit_transform:兼具fit和transform的功能：即训练＋转换，该函数适用于第一次进行标准化的时候使用，一般用于处理训练集
    x_train=transfer.fit_transform(x_train)
    x_test=transfer.transform(x_test)
    #训练模型：
    estimator=KNeighborsClassifier(n_neighbors=4)
    estimator.fit(x_train,y_train)
    #模型评估
    #准确率(正确率)
    #法1：直接使用score函数
    myscore=estimator.score(x_test,y_test)
    print(f'myscore-->{myscore}')
    #法2：利用sklearn.metrics包中的accuracy_score方法
    y_pre=estimator.predict(x_test)
    acscore=accuracy_score(y_true=y_test,y_pred=y_pre)
    print(f'acscore-->{acscore}')
    #模型预测
    mydata=[[5.1,3.5,1.4,0.2],[4.6,3.1,1.5,0.2]]
    mydata=transfer.transform(mydata)
    mypre=estimator.predict(mydata)
    mypreprob=estimator.predict_proba(mydata)
    print(f'mypre:{mypre},mypreprob:{mypreprob}')

     
if __name__ == '__main__':
    #dm01_loadiris()
    dm02_showiris()
    #dm03_split_train_test()
    dm04_模型训练()