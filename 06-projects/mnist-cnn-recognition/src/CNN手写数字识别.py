import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from pathlib import Path
from PIL import Image
import joblib

def _find_base():
    start=Path(globals().get('__file__',Path.cwd())).resolve()
    for p in [start,*start.parents]:
        if (p/'data').is_dir() and (p/'src').is_dir():
            return p
    return Path.cwd()

BASEDIR=_find_base()
DATADIR=BASEDIR/'data'/'MNIST.csv'
MODELDIR=BASEDIR/'model'/'Digit Recognition.pth'
SCALERDIR=BASEDIR/'model'/'scaler.pkl'
BATCH=8
EPOCHS=10

#TODO 1.定义函数构造数据集
def create_dataset():
    data=pd.read_csv(DATADIR)
    #print(data.head(5))
    x=data.iloc[:,1:]
    x=x.astype(np.float32)
    y=data.iloc[:,0]
    #切割数据
    x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=23,train_size=0.8,stratify=y)
    #数据标准化
    transfer=StandardScaler()
    #用 .values 转成纯数组再拟合，避免 sklearn 因"带列名的 DataFrame"反复警告
    x_train=transfer.fit_transform(x_train.values)
    x_test=transfer.transform(x_test.values)
    #保存标准化器：推理时必须用同一个，否则输入分布和训练时不一致
    joblib.dump(transfer,SCALERDIR)
    #构建数据集对象
    train_dataset=TensorDataset(torch.tensor(x_train),torch.tensor(y_train.values))
    test_dataset=TensorDataset(torch.tensor(x_test),torch.tensor(y_test.values))
    
    return train_dataset,test_dataset

#TODO 2.搭建神经网络
class DigitRecognition(nn.Module):
    def __init__(self):
        super().__init__()
        #第一层卷积层和池化层
        self.conv1=nn.Conv2d(in_channels=1,out_channels=6,kernel_size=3,stride=1,padding=0)
        self.pool1=nn.MaxPool2d(kernel_size=2,stride=2,padding=0)
        #第二层卷积层和池化层
        self.conv2=nn.Conv2d(in_channels=6,out_channels=16,kernel_size=3,stride=1,padding=0)
        self.pool2=nn.MaxPool2d(kernel_size=2,stride=2,padding=0)
        #全连接层
        self.linear1=nn.Linear(400,120)
        self.linear2=nn.Linear(120,84)
        self.output=nn.Linear(84,10)
    def forward(self,x):
        x=x.reshape(-1,1,28,28)
        x=self.pool1(torch.relu(self.conv1(x)))
        x=self.pool2(torch.relu(self.conv2(x)))
        x=x.reshape(x.size(0),-1)
        x=torch.relu(self.linear1(x))
        x=torch.relu(self.linear2(x))
        return self.output(x)

#TODO 3.模型训练
def train_model(train_dataset):
    #构建数据加载器
    torch.manual_seed(23)
    train_dataloader=DataLoader(train_dataset,batch_size=BATCH,shuffle=True)
    #构建模型
    model=DigitRecognition()
    #定义损失函数
    criterion=nn.CrossEntropyLoss()
    #定义优化器
    optimizer=optim.Adam(model.parameters(),lr=0.0001)
    #训练模型
    for epoch in range(EPOCHS):
        total_loss,iter_num,start_time=0.0,0,time.time()
        for x,y in train_dataloader:
            model.train()
            y_pred=model(x)
            loss=criterion(y_pred,y)
            optimizer.zero_grad()
            loss.sum().backward()
            optimizer.step()
            total_loss+=loss.item()
            iter_num+=1
        print(f'第{epoch+1}轮训练平均损失:{total_loss/iter_num:.4f},用时：{time.time()-start_time:.4f}')
    #保存模型
    torch.save(model.state_dict(),MODELDIR)

#TODO 4.模型测试
def evaluate_model(test_dataset):
    #加载模型
    model=DigitRecognition()
    model.load_state_dict(torch.load(MODELDIR))
    model.eval()
    test_dataloader=DataLoader(test_dataset,batch_size=BATCH,shuffle=False)
    correct=0
    #推理不需要计算图，顺便也让 numpy/打印 不必再处理带梯度的张量
    with torch.no_grad():
        for x,y in test_dataloader:
            y_pred=torch.argmax(model(x),dim=1)
            correct+=((y==y_pred).sum().item())
    print(f'测试集张数:{len(test_dataset)}，预测正确:{correct}')
    print(f'准确率(Accuracy):{correct/len(test_dataset):.4f}')

def ImagePreprocessing(path,size,box):
    #RGB三通道图转化成一通道灰度图
    img=Image.open(path).convert('L')
    a=np.asarray(img,dtype=np.uint8)
    #极性矫正
    #取边缘一圈像素的值判断背景是亮色还是暗色
    border=np.concatenate([a[0],a[-1],a[:,0],a[:,-1]])
    if border.mean()>127:
        a=255-a
    #判断是否存在笔画
    ys,xs=np.where(a>30)
    if xs.size==0:
        raise ValueError(f'{path}里没有找到笔画请检查图片或阈值')
    #裁剪出笔画部分
    a=a[ys.min():ys.max()+1,xs.min():xs.max()+1]
    #压缩成对应的height,width
    h,w=a.shape
    scale=box/max(h,w)
    nw=max(1,round(w*scale))
    nh=max(1,round(h*scale))
    #按比例缩放
    crop=Image.fromarray(a).resize((nw,nh),Image.LANCZOS)
    #创建纯黑28×28的画布
    canvas=Image.new('L',(size,size),0)
    #把缩放图贴到画布中央
    canvas.paste(crop,((size-nw)//2,(size-nh)//2))
    return np.asarray(canvas,dtype=np.float32)

def use_model():
    model=DigitRecognition()
    model.load_state_dict(torch.load(MODELDIR))
    model.eval()
    #加载训练时保存的标准化器
    #必须在训练集拟合的那个 scaler 上变换，不能在单张图上重新 fit（单张图每像素只有一个值，标准差为0）
    scaler=joblib.load(SCALERDIR)
    basepath=BASEDIR/'data'/'image'
    #样本清单从 label.csv 读，以后补了多少张都能直接跑，不用回来改循环范围
    labels=pd.read_csv(basepath/'label.csv')
    ids=labels['id'].to_numpy()
    y_true=labels['label'].to_numpy()
    y_pred=[]
    for i in ids:
        path=f'{basepath}/image{int(i)}.png'
        img=ImagePreprocessing(path,28,20)
        #标准化：在 0~255 的原始像素上做，和训练时完全一致
        x=scaler.transform(img.reshape(1,-1)).astype(np.float32)
        x=torch.tensor(x).reshape(1,1,28,28)
        with torch.no_grad():
            y_pred.append((torch.argmax(model(x))).item())
    y_pred=np.asarray(y_pred)
    print(f'预测值:{y_pred}')
    print(f'真实值:{y_true}')
    print(f'预测正确数量:{(y_true==y_pred).sum()}')
    print(f'准确率:{(y_true==y_pred).sum()/len(y_true):.4f}')
    #逐类统计，报告里要按数字列正确率
    for d in range(10):
        mask=y_true==d
        if mask.sum():
            print(f'  数字{d}: 正确{int((y_pred[mask]==d).sum())}/共{int(mask.sum())}张')
    return y_pred,y_true


if __name__=='__main__':
    train_dataset,test_dataset=create_dataset()
    #train_model(train_dataset)
    evaluate_model(test_dataset)
    use_model()


