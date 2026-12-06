import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor,plot_tree
from sklearn.linear_model import LinearRegression
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt 
from pathlib import Path
BASE_PATH = Path(__file__).parent
#1.准备数据
x_trian=np.array(list(range(1,11))).reshape(-1,1)
y_train=np.array([5.56,5.7,5.91,6.4,6.8,7.05,8.9,8.7,9,9.05])
#2.数据预处理
#3.特征工程
#4.模型训练
estimator1=LinearRegression()
estimator2=DecisionTreeRegressor(max_depth=1)
estimator3=DecisionTreeRegressor(max_depth=3)
estimator1.fit(x_trian,y_train)
estimator2.fit(x_trian,y_train)
estimator3.fit(x_trian,y_train)
#5.模型预测
x_test=np.arange(0,10,0.1).reshape(-1,1)
y_pre1=estimator1.predict(x_test)
y_pre2=estimator2.predict(x_test)
y_pre3=estimator3.predict(x_test)
#6.模型评估
plt.scatter(x_trian,y_train,c='gray')
plt.plot(x_test,y_pre1,c='red',label='LinearRegression')
plt.plot(x_test,y_pre2,c='blue',label='DecisionRegression-maxdepth=1')
plt.plot(x_test,y_pre3,c='green',label='DecisionRegression-maxdepth=3')
plt.legend()
plt.xlabel('data')
plt.ylabel('target')
plt.title('Decision Tree Regression')
plt.tight_layout()
plt.savefig(BASE_PATH.parent / '笔记'/ 'image-6.png')
plt.show()