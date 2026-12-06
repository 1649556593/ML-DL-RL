import os
os.environ['OMP_NUM_THREADS']='4'  
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.metrics import calinski_harabasz_score,silhouette_score
from pathlib import Path
def dm01_sse():
    sse_list=[]
    x,y=make_blobs(n_samples=1000,n_features=2,centers=[[-1,-1],[0,0],[1,1],[2,2]],cluster_std=[0.4,0.2,0.2,0.2],random_state=23)
    for k in range(1,100):
        estimator=KMeans(n_clusters=k,max_iter=100,random_state=23)
        estimator.fit(x)
        sse_value=estimator.inertia_
        sse_list.append(sse_value)
    figure=plt.figure(figsize=(10,5))
    plt.plot(range(1,100),sse_list)
    plt.scatter(range(1,100),sse_list,c='gray')
    plt.title('SSE value')
    plt.xticks(range(0,100,3))
    plt.xlabel('k')
    plt.ylabel('sse')
    plt.grid()
    plt.tight_layout()
    plt.savefig(Path(__file__).parent.parent/'data'/'sse.png')

def dm02_sc():
    sc_list=[]
    x,y=make_blobs(n_samples=1000,n_features=2,centers=[[-1,-1],[0,0],[1,1],[2,2]],cluster_std=[0.4,0.2,0.2,0.2],random_state=23)
    for k in range(2,100):
        estimator=KMeans(n_clusters=k,max_iter=100,random_state=23)
        y_pred=estimator.fit_predict(x)
        sc_value=silhouette_score(x,y_pred)
        sc_list.append(sc_value)
    figure=plt.figure(figsize=(10,5))
    plt.plot(range(2,100),sc_list)
    plt.scatter(range(2,100),sc_list,c='gray')
    plt.title('SC value')
    plt.xticks(range(2,100,3))
    plt.xlabel('k')
    plt.ylabel('sc_value')
    plt.grid()
    plt.tight_layout()
    plt.savefig(Path(__file__).parent.parent/'data'/'sc.png')

def dm03_ch():
    ch_list=[]
    x,y=make_blobs(n_samples=1000,n_features=2,centers=[[-1,-1],[0,0],[1,1],[2,2]],cluster_std=[0.4,0.2,0.2,0.2],random_state=23)
    for k in range(2,100):
        estimator=KMeans(n_clusters=k,max_iter=100,random_state=23)
        y_pred=estimator.fit_predict(x)
        ch_value=calinski_harabasz_score(x,y_pred)
        ch_list.append(ch_value)
    figure=plt.figure(figsize=(10,5))
    plt.plot(range(2,100),ch_list)
    plt.scatter(range(2,100),ch_list,c='gray')
    plt.title('SC value')
    plt.xticks(range(2,100,3))
    plt.xlabel('k')
    plt.ylabel('sc_value')
    plt.grid()
    plt.tight_layout()
    plt.savefig(Path(__file__).parent.parent/'data'/'ch.png')

if __name__=='__main__':
    dm01_sse()
    dm02_sc()
    dm03_ch()