import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import time
from pathlib import Path
from torchsummary import summary
BASEDIR=Path(__file__).parent
DATADIR=BASEDIR.parent / 'data' / '手机价格分类.csv'
MODELDIR=BASEDIR.parent / 'model' /'phone.pth'
"""
优化思路：
优化方法：SGD->Adam
学习率：0.001->0.0001
对数据进行标准化
增加网络的深度，每层神经元数量
调整训练的轮数
"""
#TODO 1.定义函数，构造数据集
def create_dataset()->tuple[TensorDataset,TensorDataset,int,int]:
    data=pd.read_csv(DATADIR) 
    x=data.iloc[:,:-1]
    y=data.iloc[:,-1]
    x=x.astype(np.float32)
    #优化：数据标准化
    x_train,x_test,y_train,y_test=train_test_split(x,y,random_state=23,train_size=0.8,stratify=y)
    transfer=StandardScaler()
    x_train=transfer.fit_transform(x_train)
    x_test=transfer.transform(x_test)
    train_dataset=TensorDataset(torch.tensor(x_train),torch.tensor(y_train.values))
    test_dataset=TensorDataset(torch.tensor(x_test),torch.tensor(y_test.values))
    return train_dataset,test_dataset,x_train.shape[1],len(np.unique(y))
#TODO 2.搭建神经网络
class PhonePriceModle(nn.Module):
    def __init__(self,input_dim,output_dim):
        super().__init__()
        #优化2增加神经网络深度
        self.linear1=nn.Linear(input_dim,128)
        self.linear2=nn.Linear(128,256)
        self.linear3=nn.Linear(256,512)
        self.linear4=nn.Linear(512,128)
        self.output=nn.Linear(128,output_dim)
    def forward(self,x):
        x=torch.relu(self.linear1(x))
        x=torch.relu(self.linear2(x))
        x=torch.relu(self.linear3(x))
        x=torch.relu(self.linear4(x))
        x=self.output(x)
        return x
#TODO 3.模型训练
def train_model(train_dataset,input_dim,output_dim):
    train_loader=DataLoader(train_dataset,batch_size=16,shuffle=True)
    model=PhonePriceModle(input_dim=input_dim,output_dim=output_dim)
    criterion=nn.CrossEntropyLoss()
    optimizer=optim.Adam(model.parameters(),lr=0.0001)
    epochs=200
    for epoch in range(epochs):
        total_loss,batch_num=0.0,0
        start=time.time()
        for x,y in train_loader:
            #切换模型（状态）
            model.train()
            y_pred=model(x)
            loss=criterion(y_pred,y)
            optimizer.zero_grad()
            loss.sum().backward()
            optimizer.step()
            total_loss+=loss.item()
            batch_num+=1
        print(f'epoch:{epoch+1},loss:{total_loss/batch_num:.4f},time:{time.time()-start:.2f}s')
    torch.save(model.state_dict(),MODELDIR)
#TODO 4.模型测试
def evaluate(test_dataset,input_dim,output_dim):
    model=PhonePriceModle(input_dim=input_dim,output_dim=output_dim)
    model.load_state_dict(torch.load(MODELDIR))
    test_loader=DataLoader(test_dataset,batch_size=16,shuffle=False)
    correct=0
    for x,y in test_loader:
        model.eval()
        y_pred=model(x)
        #根据加权求和得到类别，用argmax()获取最大值对应的下标
        y_pred=torch.argmax(y_pred,dim=1)#表示逐行处理
        #print(f'y_pred:{y_pred}')
        correct+=(y_pred==y).sum()
    print(correct)
    print(f'准确率(Accuracy):{correct/len(test_dataset):.4f}')


if __name__=='__main__':
    train_dataset,test_dataset,input_dim,output_dim=create_dataset()
    model=PhonePriceModle(input_dim=input_dim,output_dim=output_dim)
    #参1模型对象，参2输入数据的形状（每批次大小，输入特征数）
    #summary(model,input_size=(16,input_dim))
    train_model(train_dataset,input_dim,output_dim)
    evaluate(test_dataset,input_dim,output_dim)
