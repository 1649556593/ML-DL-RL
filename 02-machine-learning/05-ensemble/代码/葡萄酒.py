import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import classification_report,accuracy_score

#1.导入数据
BASE_PATH = Path(__file__).parent
DATA_PATH = BASE_PATH.parent / 'data' / 'wine.csv'
wine_data=pd.read_csv(DATA_PATH)

#2.数据预处理
#2.1去除多余标签和特征列
wine_data=wine_data[wine_data['Class label']!=1]
print(wine_data.info())
print(wine_data['Class label'].unique())
x=wine_data[['Alcohol','Hue']]
#2.2将分类标签转换为从0到n_classes−1的整数编码
y=wine_data['Class label']
le=LabelEncoder()
y=le.fit_transform(y)
x_train,x_test,y_train,y_test=train_test_split(x,y,train_size=0.8,random_state=23)
#3.特征工程

#4.模型训练\预测\评估
#场景一：单一决策树充当弱分类器
estimator1=DecisionTreeClassifier(max_depth=3)
estimator1.fit(x_train,y_train)
y_pre=estimator1.predict(x_test)
print(f'单一决策树模型评估分数：{accuracy_score(y_true=y_test,y_pred=y_pre)}')
#场景二：Adaboost->集成学习，CART树，200课
estimator2=AdaBoostClassifier(estimator=estimator1,n_estimators=200,learning_rate=0.1)
estimator2.fit(x_train,y_train)
y_pre2=estimator2.predict(x_test)
print(f'Adaboost模型评估分数：{accuracy_score(y_true=y_test,y_pred=y_pre2)}')
