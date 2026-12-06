import pandas as pd
from sklearn.metrics import confusion_matrix,precision_score,recall_score,f1_score
#1.定义变量
y_test=['恶性','恶性','恶性','恶性','恶性','恶性','良性','良性','良性','良性']
y_predA=['恶性','恶性','恶性','良性','良性','良性','良性','良性','良性','良性']
y_predB=['恶性','恶性','恶性','恶性','恶性','恶性','恶性','恶性','恶性','良性']
#2.标签标记正反例
label=['恶性','良性']
df_label=['恶性(正例)','良性(假例)']
cm_A=confusion_matrix(y_test,y_predA)
cm_B=confusion_matrix(y_test,y_predB)
#3.为了测试结果更好看，把上述的混淆矩阵转化成dataframe
cm_A=pd.DataFrame(cm_A,columns=df_label,index=df_label)
cm_B=pd.DataFrame(cm_B,columns=df_label,index=df_label)
print(cm_A)
print(cm_B)
#4.计算模型的精确召回F1
print(f'模型A精确率：{precision_score(y_test,y_predA,pos_label='恶性')}')
print(f'模型A召回率：{recall_score(y_test,y_predA,pos_label='恶性')}')
print(f'模型A F1：{f1_score(y_test,y_predA,pos_label='恶性')}')
print(f'模型B精确率：{precision_score(y_test,y_predB,pos_label='恶性')}')
 