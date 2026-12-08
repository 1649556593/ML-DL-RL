import torch
import torch.nn as nn
from torchvision.datasets import CIFAR10
from torchvision.transforms import ToTensor 
import torch.optim as optim
from torch.utils.data import DataLoader
import time
import matplotlib.pyplot as plt
from torchsummary import summary
from pathlib import Path
import numpy as np
import onnxruntime as ort       
BASEDIR=Path(__file__).parent.parent
ONNX_MODEL_PATH=Path(__file__).parent/'CIFAR10_model.onnx'
DATADIR=BASEDIR/'数据集'
MODELDIR=BASEDIR/'model'/'CIFAR10.pth'
BATCH_SIZE=8
EPOCHS=10
"""
优化方向：
增加卷积核数量
增加全连接层的参数量
调整学习率
调整优化方法
调整激活函数
""" 

#TODO 1.获取训练测试数据集
def create_dataset():
    train_dataset=CIFAR10(DATADIR,train=True,transform=ToTensor(),download=True)
    test_dataset=CIFAR10(DATADIR,train=False,transform=ToTensor(),download=True)
    return train_dataset,test_dataset

#TODO 2.模型构建
class ImageClassification(nn.Module):
    def __init__(self):
        super().__init__()
        #第一个卷积层和池化层
        self.conv1=nn.Conv2d(in_channels=3,out_channels=6,kernel_size=3,stride=1,padding=0)
        self.pool1=nn.MaxPool2d(kernel_size=2,stride=2,padding=0)
        #第二个卷积层和池化层
        self.conv2=nn.Conv2d(in_channels=6,out_channels=16,kernel_size=3,stride=1,padding=0)
        self.pool2=nn.MaxPool2d(kernel_size=2,stride=2,padding=0)
        #全连接层
        self.linear1=nn.Linear(576,120)
        self.linear2=nn.Linear(120,84)
        self.output=nn.Linear(84,10)
    def forward(self,x):
        x=self.pool1(torch.relu(self.conv1(x)))
        x=self.pool2(torch.relu(self.conv2(x)))
        x=x.reshape(x.size(0),-1)
        x=torch.relu(self.linear1(x))
        x=torch.relu(self.linear2(x))
        return self.output(x)

#TODO 3.模型训练
def train_model(train_dataset):
    dataLoader=DataLoader(train_dataset,batch_size=BATCH_SIZE,shuffle=True)
    model=ImageClassification()
    criterion=nn.CrossEntropyLoss()
    optimizer=optim.Adam(model.parameters(),lr=1e-3)
    for epoch in range(EPOCHS):
        total_loss,total_samples,total_correct,start=0.0,0,0,time.time()
        for x,y in dataLoader:
            model.train()
            y_pred=model(x)
            loss=criterion(y_pred,y)
            optimizer.zero_grad()
            loss.sum().backward()
            optimizer.step()
            total_loss+=loss.item()
            total_samples+=1
            #print(f'第{total_samples}批预测正确数量{(torch.argmax(y_pred,dim=-1)==y).sum()}')
        print(f'第{epoch+1}轮训练平均损失:{total_loss/total_samples},用时:{time.time()-start:.4f}s')
    torch.save(model.state_dict(),MODELDIR)
    model.eval()                                    #切换推理模式
    dummy_input = torch.randn(1, 3, 32, 32)         #虚拟输入
    torch.onnx.export(  
        model,                                      #要导出的模型
        dummy_input,                                #虚拟输入，导出器会通过这个输入跑一遍模型从而记录下所有的计算步骤
        ONNX_MODEL_PATH,                            #要导出的路径和文件名
        input_names=['input'],                      #指定模型输入节点名称为input，在后续使用ONNXRuntime进行推理时，用于指定输入数据的键名
        output_names=['output'],                    #指定模型输出节点名称为output
        dynamic_axes={
        'input': {0: 'batch_size'},
        'output': {0: 'batch_size'}
        },
        opset_version=17                            #导出的ONNX算子集版本
    )
    print('PyTorch模型和ONNX模型保存成功！')

def onnx_CIFAR10(test_dataset):
    session=ort.InferenceSession(ONNX_MODEL_PATH)
    input_name=session.get_inputs()[0].name
    output_name=session.get_outputs()[0].name
    print(f'模型输入节点名：{input_name}')
    print(f'模型输出节点名：{output_name}')
    print(f'模型输入维度：{session.get_inputs()[0].shape}')
    test_loader=DataLoader(test_dataset,batch_size=BATCH_SIZE,shuffle=False)
    correct=0
    print('开始ONNX模型推理测试/')
    start=time.time()
    for x,y in test_loader:
        outputs=session.run([output_name],{input_name:x.numpy()})
        y_pred=np.argmax(outputs[0],axis=1)
        correct+=(y_pred==y).sum()
    print(f'预测正确的数量:{correct}')
    print(f'准确率(Accucacy):{correct/len(test_dataset):.4f}')
    print(f'评估耗时：{(time.time()-start):.4f}s')

#TODO 4.模型测试
def evaluate_model(test_dataset):
    model=ImageClassification()
    model.load_state_dict(torch.load(MODELDIR))
    test_loader=DataLoader(test_dataset,batch_size=BATCH_SIZE,shuffle=False)
    correct=0
    for x,y in test_loader:
        model.eval()
        y_pred=model(x)
        y_pred=torch.argmax(y_pred,dim=1)
        correct+=(y_pred==y).sum()
    print(correct)
    print(f'准确率(Accucacy):{correct/len(test_dataset):.4f}')
    
if __name__=='__main__':
    train_dataset,test_dataset=create_dataset()
    #查看模型参数，参1模型，惨2输入维度(CHW),参3批次大小
    #model=ImageClassification()
    #summary(model,(3,32,32),batch_size=BATCH_SIZE)
    #train_model(train_dataset)
    onnx_CIFAR10(test_dataset)
    #evaluate_model(test_dataset)
