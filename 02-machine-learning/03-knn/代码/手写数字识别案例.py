from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from collections import Counter
from sklearn.metrics import accuracy_score
import joblib
#忽略警告
import warnings
warnings.filterwarnings('ignore',module='sklearn')

# 不管从哪个目录运行，都以本文件所在目录为基准找数据
BASE_DIR  = Path(__file__).parent          # 代码/
ROOT_DIR  = BASE_DIR.parent                # KNN算法/
CSV_PATH  = ROOT_DIR / "data" / "train.csv"
PNG_PATH  = ROOT_DIR / "data" / "demo.png"
PKL_PATH  = ROOT_DIR / "model" / "手写数字识别.pkl"

# 接收用户所传索引打印出来对应的图片
def show_dig(idx):
    df = pd.read_csv(CSV_PATH)
    if idx<0 or idx>len(df)-1:
        print('索引越界')
        return
    x=df.iloc[:,1:]
    y=df.iloc[:,0]
    print(f'要打印的数字是:{y[idx]}')
    print(f'所有的标签:{Counter(y)}')
    x=x.iloc[idx].values.reshape(28,28)
    plt.imshow(x,cmap='gray')
    plt.axis('off')
    plt.show()

def train_model():
    #1.加载数据
    df = pd.read_csv(CSV_PATH)
    #2.数据预处理
    x=df.iloc[:,1:]
    y=df.iloc[:,0]
    print(f'x的形状：{x.shape}')
    print(f'y的形状：{y.shape}')
    #3.特征工程
    x = x / 255
    #参5：参考y值进行抽取(标签抽取)保持数据标签比例
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=24,stratify=y)
    #4.模型训练
    estimator=KNeighborsClassifier(n_neighbors=3)
    estimator.fit(x_train,y_train)
    #5.模型评估
    y_pre=estimator.predict(x_test)
    my_score=accuracy_score(y_test,y_pre)
    print(f'评估分数：{my_score}')
    #模型保存
    joblib.dump(estimator,filename=PKL_PATH) #pickle文件：Python(Pandas)独有的文件类型

#6.模型预测
def use_model():
    img=plt.imread(PNG_PATH) # matplotlib 的 imread 读 8 位 PNG 时会自动 /255 也就是归一化
    plt.imshow(img,cmap='gray')
    plt.axis('off')
    plt.show()

    img=img.reshape(1,784)
    estimator=joblib.load(PKL_PATH)
    y_pre=estimator.predict(img)
    print(f'预测结果为：{y_pre}')

if __name__=='__main__':
    #show_dig(40)
    train_model()
    #use_model()