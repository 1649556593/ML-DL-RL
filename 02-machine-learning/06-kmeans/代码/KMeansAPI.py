import os
os.environ['OMP_NUM_THREADS']='4'  
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.metrics import calinski_harabasz_score #评价指标，值越大聚类效果越好         

#参1样本数量，参2特征数量，参3样本标签数，参4标注差，参5随机种子
x,y=make_blobs(n_samples=1000,n_features=2,centers=4,cluster_std=1.0,random_state=23)
#参1横坐标，参2纵坐标，参3颜色
plt.scatter(x[:,0],x[:,1])
plt.show()
estimator=KMeans(n_clusters=4)
y_pred=estimator.fit_predict(x)
print(y_pred)
plt.scatter(x[:,0],x[:,1],c=y_pred)
plt.show()
print(f'评价指标(评分)：{calinski_harabasz_score(x,y_pred)}')