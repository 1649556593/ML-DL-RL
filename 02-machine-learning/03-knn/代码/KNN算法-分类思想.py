# 1.导包
from sklearn.neighbors import KNeighborsClassifier
# 2.准备数据集
x_train=[[0],[1],[2],[2],[3]]   # 训练集特征,因为特征可以有多个特征，所以是一个二维数组
y_train=[0,0,1,1,1]           # 训练集标签，因为标签是离散的，所以是一个一维数组
x_test=[[5],[2]]                # 测试机的特征数据
# 3.创建
#estimator:估计器，模型对象，也可以用变量名model做接收
estimator=KNeighborsClassifier(n_neighbors=2)
# 4.模型训练
#传入训练集特征和标签
estimator.fit(x_train,y_train)
# 5.模型预测
#传入测试集的特征
y_pre=estimator.predict(x_test)
# 6.打印预测值
print(f'预测值为:{y_pre}')