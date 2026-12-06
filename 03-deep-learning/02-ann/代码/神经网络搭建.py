import torch
import torch.nn as nn
from torchsummary import summary 

# TODO:1.搭建神经网络，完成初始化：父类成员，及神经网络搭建
class ModelDemo(nn.Module):
    #nn.Module已经是写好的神经网络
    def __init__(self):
        #super表示父类，直接调用父类的初始函数进行初始化
        super().__init__()
        #搭建神经网络->隐藏层＋输入层
        self.linear1=nn.Linear(3,3)
        self.linear2=nn.Linear(3,2)
        self.output=nn.Linear(2,2)
        #对隐藏层参数初始化
        nn.init.xavier_normal_(self.linear1.weight)
        nn.init.zeros_(self.linear1.bias)

        nn.init.kaiming_normal_(self.linear2.weight)
        nn.init.zeros_(self.linear2.bias)
        #前向传播
    def forward(self,x):
        #第一层隐藏层计算：加权求和+激活函数
        x=torch.sigmoid(self.linear1(x))
        x=torch.relu(self.linear2(x))
        x=torch.softmax(self.output(x),dim=-1)#按行计算
        return x

# TODO:2.模型训练
def train():
    my_model=ModelDemo()
    print(f'my_model:{my_model}')
    data=torch.randn(size=(5,3))
    output=my_model(data)   #自动调用forward方法进行前向传播，output是正向传播预测
    print(f'output:{output}')
    print(f'=====计算模型参数=====\n')
    summary(my_model,input_size=(5,3))
    for name,param in my_model.named_parameters():
        print(f'name:{name}')
        print(f'param:{param}')

if __name__=='__main__':
    train()
        
