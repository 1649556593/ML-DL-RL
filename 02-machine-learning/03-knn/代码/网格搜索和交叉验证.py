from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split,GridSearchCV #分割训练集与测试集
from sklearn.preprocessing import StandardScaler     #数据标准化
from sklearn.neighbors import KNeighborsClassifier   #KNN算法
from sklearn.metrics import accuracy_score           #模型评估，计算模型预测准确率
def dm01_模型训练():
    #加载数据
    my_dataset=load_iris()
    #数据预处理（数据标准化）
    x_train,x_test,y_train,y_test=train_test_split(my_dataset.data,my_dataset.target,test_size=0.2,random_state=30)
    #特征工程：特征预处理
    transfer=StandardScaler()
    #fit_transform:兼具fit和transform的功能：即训练＋转换，该函数适用于第一次进行标准化的时候使用，一般用于处理训练集
    x_train=transfer.fit_transform(x_train)
    x_test=transfer.transform(x_test)
    #创建GridSearchCV对象（只是进行配置还没有实际去训练，给出一份计划）
    estimator=KNeighborsClassifier()
    param_dict={'n_neighbors':[i for i in range(1,11)]}
    estimator=GridSearchCV(estimator,param_dict,cv=4) 
    #模型训练:
    estimator.fit(x_train,y_train)
    #寻找最优参数，使用网格搜索+交叉验证方式
    
    #打印最优超参组合
    print(f'最优评分：{estimator.best_score_}')
    print(f'最优超参组合：{estimator.best_params_}')
    print(f'最优评估器对象：{estimator.best_estimator_}')
    print(f'具体交叉验证数据：{estimator.cv_results_}')

    #模型评估
    estimator=KNeighborsClassifier(n_neighbors=4)
    estimator.fit(x_train,y_train)
    y_pre=estimator.predict(x_test)
    my_score=accuracy_score(y_test,y_pre)
    print(f"最终得分:{my_score}")
    
if __name__ == '__main__':
    dm01_模型训练()