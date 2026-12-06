import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
#1.导入数据
BASE_DIR  = Path(__file__).parent
ROOT_DIR  = BASE_DIR.parent
DATA_DIR  = ROOT_DIR / "data" / "breast-cancer-wisconsin.csv"
data=pd.read_csv(DATA_DIR)

#2.数据预处理
#print(data.head(10))
data.replace('?',np.nan,inplace=True)
#print(data.isna().any(axis=1).sum())
data.dropna(axis=1,inplace=True)

#3.特征工程
#特征提取
x=data.iloc[:,1:-1].to_numpy()
y=data.iloc[:,-1].to_numpy()
print(x[:5,:])
print(y[:5])
#切割训练集和测试集
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=23)
#创建标准化对象
transfer=StandardScaler()
x_train=transfer.fit_transform(x_train)
x_test=transfer.transform(x_test)

#4.模型训练
estimator=LogisticRegression()
estimator.fit(x_train,y_train)

#5.模型预测
y_pre=estimator.predict(x_test)

#6.模型评估
#my_score=accuracy_score(y_true=y_test,y_pred=y_pre)
#print(f'预测分数{my_score}')



