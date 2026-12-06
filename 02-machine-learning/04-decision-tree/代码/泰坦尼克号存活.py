import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier,plot_tree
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
#4.模型训练
estimator=DecisionTreeClassifier(max_depth=10)
estimator.fit(x_train,y_train)
#5.模型预测
y_pre=estimator.predict(x_test)
#6.模型评估
print(f'分类评估报告:{classification_report(y_test,y_pre)}')
#7.决策树图
plt.figure(figsize=(30,20))
plot_tree(estimator,filled=True,max_depth=10)
plt.savefig(BASE_PATH.parent / 'data' / 'my_titanic.png')
plt.show()