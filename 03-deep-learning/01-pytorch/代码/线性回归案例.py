import torch
from torch import Tensor
from numpy import ndarray
from torch.utils.data import TensorDataset  #构建数据集对象
from torch.utils.data import DataLoader     #数据加载器
from torch import nn                        #nn模块有平方损失函数和假设函数
from torch import optim                     #optim模块中有优化器函数
from sklearn.datasets import make_regression#创建线性回归模型数据集
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif']=['SimHei'] #正常显示中文标签
plt.rcParams['axes.unicode_minus']=False   #正常显示负号

#numpy对象->张量Tensor->数据集对象TensorDataset->数据加载器DataLoader

def create_dataset()->tuple[Tensor,Tensor,ndarray]:
    x,y,coef=make_regression(
        n_samples=100,
        n_features=1,
        noise=10,
        coef=True,
        random_state=3
    ) 
    x=torch.tensor(x,dtype=torch.float32)
    y=torch.tensor(y,dtype=torch.float32)
    return x,y,coef

def train(x:Tensor,y:Tensor,coef:ndarray):
    #1.创建数据集对象
    dataset=TensorDataset(x,y)
    #2.创建数据集加载器对象
    #参1数据集，参2批次大小，参3：是否打乱数据(训练集打乱测试集不打乱)
    """
    batch_size (int, optional): how many samples per batch to load
    """
    dataLoader=DataLoader(dataset,batch_size=16,shuffle=True)
    #3.创建初始线性回归模型
    #参1输入特征维度，参2输出特征（标签）维度
    model=nn.Linear(in_features=1,out_features=1)
    #4.调用损失函数对象
    criterion=nn.MSELoss()
    #5.创建优化器对象
    optimizer=optim.SGD(model.parameters(),lr=0.01)
    #6.具体的训练过程
    epochs,loss_list,total_loss,total_sample=100,[],0.0,0
    for epoch in range(epochs):
        for train_x,train_y in dataLoader:
            #模型预测
            y_pred=model(train_x)
            #计算没批的平均损失
            loss=criterion(y_pred,train_y.reshape(-1,1))                
            #计算总损失
            total_loss+=loss.item()  #item取值
            total_sample+=1          #x训练了多少批
            #梯度清零+反向传播+梯度更新
            optimizer.zero_grad()
            loss.backward()     
            optimizer.step()
        #把本轮的平均损失添加到表中
        loss_list.append(total_loss/total_sample)
        print(f'轮数：{epoch+1},平均损失值：{total_loss/total_sample}')
    print(f'100轮平均损失分别为:{loss_list}')
    print(f'模型参数，权重：{model.weight},偏置：{model.bias}')

    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot(range(epochs),loss_list)
    axes[1].scatter(x,y)
    y_pred=torch.tensor(data=[v*model.weight+model.bias for v in x])
    y_true=torch.tensor(data=[v*coef+14.5 for v in x])
    axes[1].plot(x,y_pred,color='red',label='预测值')
    axes[1].plot(x,y_true,color='green',label='真实值')
    plt.tight_layout()
    plt.legend()
    plt.show()



if __name__ == '__main__':
    x,y,coef=create_dataset()
    train(x,y,coef)