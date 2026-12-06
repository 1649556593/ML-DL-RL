import numpy as np
import pandas as pd
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,classification_report
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR.parent / "data" / "churn.csv"
def dm01_data_preprocessing()->pd.DataFrame:
    #读取csv文件获取df对象
    churn_df=pd.read_csv(DATA_DIR)
    print(churn_df.head(5))
    #因为Churn和gender搜是字符串，所以需要one-hot编码
    churn_df=pd.get_dummies(churn_df,columns=['Churn','gender'])
    churn_df.drop(['gender_Female','Churn_No'],axis=1,inplace=True)
    print(churn_df.head(5))
    #修改列明Churn_Yes作为标签列
    churn_df.rename(columns={'Churn_Yes':'flag'},inplace=True)
    print(churn_df.head(5))
    return churn_df

def dm02_data_visualization(churn_df:pd.DataFrame):
    """
    Index(['Partner_att', 'Dependents_att', 'landline', 'internet_att',
       'internet_other', 'StreamingTV', 'StreamingMovies', 'Contract_Month',
       'Contract_1YR', 'PaymentBank', 'PaymentCreditcard', 'PaymentElectronic',
       'MonthlyCharges', 'TotalCharges', 'flag', 'gender_Male']
    """
    #数据可视化
    sns.countplot(data=churn_df,x='Contract_Month',hue='flag')
    plt.show()

def dm03_logistic_regression(churn_df:pd.DataFrame):
    #数据预处理
    x=churn_df[['Contract_Month','internet_other','PaymentElectronic']].to_numpy()
    y=churn_df['flag'].to_numpy()
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=23,stratify=y)
    #特征工程
    #模型训练
    estimator=LogisticRegression()
    estimator.fit(x_train,y_train)
    #模型预测
    y_pre=estimator.predict(x_test)
    #模型评估
    print(y_pre)
    print(f'正确率:{accuracy_score(y_true=y_test,y_pred=y_pre)}')
    print(f'精确率:{precision_score(y_test,y_pred=y_pre,pos_label=False)}')
    print(f'召回率:{recall_score(y_test,y_pred=y_pre,pos_label=False)}')
    print(f'f1分数:{f1_score(y_test,y_pred=y_pre,pos_label=False)}')
    print(f'分类评估报告:\n{classification_report(y_test,y_pre)}')
    """
    宏平均:不考虑样本(根据y分)的比例直接求各类样本的f1平均值，如这里的False和True
    比如 3 个类别的 F1 分别是 0.8、0.6、0.4，则：Macro-F1 = (0.8 + 0.6 + 0.4) / 3 = 0.6
    权重平均：考虑样本比例求各类样本f1平均值
    Weighted-F1 = (0.8×80 + 0.6×15 + 0.4×5) / 100 = 0.75
    """

if __name__=='__main__':
    churn_df=dm01_data_preprocessing()
    #dm02_data_visualization(churn_df)
    dm03_logistic_regression(churn_df)