import os
os.environ['OMP_NUM_THREADS']='4'  
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import make_blobs
from sklearn.metrics import calinski_harabasz_score,silhouette_score
from pathlib import Path
import numpy as np
plt.rcParams['font.sans-serif'] = ['SimHei']      # 用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False 

def dm01_find_k():
    df=pd.read_csv(Path(__file__).parent.parent/'data'/'customers.csv')
    x=df[['Annual Income (k$)','Spending Score (1-100)']]
    print(x.head(5))
    sse_list=[]
    sc_list=[]
    ch_list=[]
    for k in range(1,100):
        estimator=KMeans(n_clusters=k,max_iter=100,random_state=23)
        y_pred=estimator.fit_predict(x)
        sse_list.append(estimator.inertia_)
        if k>=2:
            sc_list.append(silhouette_score(x,y_pred))
            ch_list.append(calinski_harabasz_score(x,y_pred))
    plt.figure(figsize=(10,10))
    plt.subplot(3,1,1)
    plt.scatter(range(1,100),sse_list)
    plt.plot(range(1,100),sse_list)
    plt.title('SSE value')
    plt.xlabel='k'
    plt.ylabel='value'
    plt.xticks(range(0,100,3))
    plt.grid()

    plt.subplot(3,1,2)
    plt.scatter(range(2,100),sc_list)
    plt.plot(range(2,100),sc_list)
    plt.title('SC value')
    plt.xlabel='k'
    plt.ylabel='value'
    plt.xticks(range(0,100,3))
    plt.grid()

    plt.subplot(3,1,3)
    plt.scatter(range(2,100),ch_list)
    plt.plot(range(2,100),ch_list)
    plt.title('CH value')
    plt.xlabel='k'
    plt.ylabel='value'
    plt.xticks(range(0,100,3))
    plt.grid()

    plt.tight_layout()
    plt.savefig(Path(__file__).parent.parent/'data'/'k选取.png')
    plt.show()

def dm02_train_predict_evaluate():
    df=pd.read_csv(Path(__file__).parent.parent/'data'/'customers.csv')
    x=df[['Annual Income (k$)','Spending Score (1-100)']]
    print(np.array(x.values))
    estimator=KMeans(n_clusters=5,max_iter=100,random_state=23)
    y_pred=estimator.fit_predict(x)
    plt.figure(figsize=(6,5))
    plt.scatter(x.values[y_pred==0,0],x.values[y_pred==0,1],c='red')
    plt.scatter(x.values[y_pred==1,0],x.values[y_pred==1,1],c='blue')
    plt.scatter(x.values[y_pred==2,0],x.values[y_pred==2,1],c='green')
    plt.scatter(x.values[y_pred==3,0],x.values[y_pred==3,1],c='yellow')
    plt.scatter(x.values[y_pred==4,0],x.values[y_pred==4,1],c='orange')
    plt.title('聚类分析结果')
    plt.xlabel('Annual Income (k$)')
    plt.ylabel('Spending Score (1-100)')
    plt.tight_layout()
    plt.show()


    
    
if __name__=='__main__':
    dm01_find_k()
    dm02_train_predict_evaluate()