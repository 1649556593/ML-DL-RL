import torch.nn as nn
def dm01():
    #创建一个线性层，输入维度5输出维度3  
    linear=nn.Linear(5,3)
    #对权重进行随机初始化，从0-1均匀分布产生参数
    nn.init.uniform_(linear.weight)
    #对偏置进行随机初始化，从0-1均匀分布产生参数
    nn.init.uniform_(linear.bias)
    print(linear.weight.data)
    print(linear.bias.data)

def dm02():
    linear=nn.Linear(5,3)
    nn.init.constant_(linear.weight,3)
    nn.init.uniform_(linear.bias)
    print(linear.weight.data)
    print(linear.bias.data)

def dm03():
    linear=nn.Linear(5,3)
    nn.init.zeros_(linear.weight,3)
    nn.init.uniform_(linear.bias)
    print(linear.weight.data)
    print(linear.bias.data)

def dm04():
    linear=nn.Linear(5,3)
    nn.init.ones_(linear.weight,3)
    nn.init.uniform_(linear.bias)
    print(linear.weight.data)
    print(linear.bias.data)

def dm05():
    linear=nn.Linear(5,3)
    nn.init.normal_(linear.weight,3)
    nn.init.uniform_(linear.bias)
    print(linear.weight.data)
    print(linear.bias.data)

def dm06():
    linear=nn.Linear(5,3)
    nn.init.kaiming_uniform_(linear.weight,3)
    nn.init.uniform_(linear.bias)
    print(linear.weight.data)
    print(linear.bias.data)

def dm07():
    linear=nn.Linear(5,3)
    nn.init.kaiming_normal_(linear.weight,3)
    nn.init.uniform_(linear.bias)
    print(linear.weight.data)
    print(linear.bias.data)

def dm08():
    linear=nn.Linear(5,3)
    nn.init.xavier_uniform_(linear.weight,3)
    nn.init.uniform_(linear.bias)
    print(linear.weight.data)
    print(linear.bias.data)

def dm09():
    linear=nn.Linear(5,3)
    nn.init.xavier_normal_(linear.weight,3)
    nn.init.uniform_(linear.bias)
    print(linear.weight.data)
    print(linear.bias.data)

if __name__=='__main__':
    dm01()   #均匀分布随机初始化
    dm02()   #固定初始化
    dm03()   #全0初始化
    dm04()   #全1初始化
    dm05()   #正态分布
    dm06()   #kaiming均匀分布
    dm07()   #kaiming正态分布
    dm06()   #xavier均匀分布
    dm07()   #xavier正态分布