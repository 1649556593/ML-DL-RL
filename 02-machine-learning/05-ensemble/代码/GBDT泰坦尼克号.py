import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt 
BASE_PATH = Path(__file__).parent
DATA_PATH = BASE_PATH.parent / 'data' / 'titanic.csv'
#1.数据提取
titanic_data=pd.read_csv(DATA_PATH)
print(titanic_data.info())
"""
Index(['PassengerId', 'Survived', 'Pclass', 'Name', 'Sex', 'Age', 'SibSp',
       'Parch', 'Ticket', 'Fare', 'Cabin', 'Embarked'],
      dtype='str')
"""
#2.数据预处理
titanic_data=titanic_data.dropna(subset=['Embarked'])
x=titanic_data[['Pclass','Sex', 'Age']]
y=titanic_data['Embarked']
x['Age']=x['Age'].fillna(x['Age'].mean())
x=pd.get_dummies(x,columns=['Sex'])
print(x.info())
print(y.info())
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=23)
#3.特征工程
#4.模型训练,预测，评估
#(一)单一决策树
estimator1=GradientBoostingClassifier(max_depth=10)
estimator1.fit(x_train,y_train)
y_pre1=estimator1.predict(x_test)
print(f'单一决策树预测分数:{estimator1.score(x_test,y_test)}')
#(二)GBDT
estimator2=RandomForestClassifier(n_estimators=100,max_depth=10)
estimator2.fit(x_train,y_train)
y_pre2=estimator2.predict(x_test)
print(f'GBDT算法预测分数:{estimator2.score(x_test,y_test)}')
#(三)GBDT加网格搜索
estimator3=RandomForestClassifier()
params={'n_estimators':[60,90,100,130,150],'max_depth':[3,5,7,9]}
gs_estimator=GridSearchCV(estimator3,param_grid=params,cv=5)
gs_estimator.fit(x_train,y_train)
y_pre3=gs_estimator.predict(x_test)
print(f'GBDT+网格搜索算法预测分数:{gs_estimator.score(x_test,y_test)}')
print(f'平均分最高的参数组合：{gs_estimator.best_params_}')
#print(f'单一决策树分类评估报告:{classification_report(y_test,y_pre1)}')
#print(f'随机森林算法分类评估报告:{classification_report(y_test,y_pre2)}')

