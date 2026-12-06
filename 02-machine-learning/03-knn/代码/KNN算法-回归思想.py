# 1.导包
from sklearn.neighbors import KNeighborsRegressor
# 2.准备数据集
x_train=[[0,0,1],[1,1,0],[3,3,10],[4,11,12]]
y_train=[0.1,0.2,0.3,0.4]
x_test=[[2,3,4],[2,7,8]]
# 3.创建
estimator=KNeighborsRegressor(n_neighbors=3)
# 4.训练
estimator.fit(x_train,y_train)
# 5.预测
y_pre=estimator.predict(x_test)

print(f'预测值为:{y_pre}')
