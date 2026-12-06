import torch
import torch.nn as nn
import torch.optim as optim

def dm01_momentum():
    w=torch.tensor([1.0],requires_grad=True,dtype=torch.float32)
    #创建优化器->基于SGD加入参数mometum就是动量法
    optimizer=optim.SGD(params=[w],lr=0.01,momentum=0.9)
    #默认momentum为0也就是只考虑本次梯度
    for i in range(0,100):
        criterion=((w**2)/2.0)
        optimizer.zero_grad()
        criterion.sum().backward()
        optimizer.step()
        print(f'w:{w},w.grad:{w.grad}')

def dm02_AdaGrad():
    w=torch.tensor([1.2],requires_grad=True,dtype=torch.float32)
    criterion=((w**2)+2)
    optimizer=optim.Adagrad(params=[w],lr=0.01)
    for i in range(0,100):
        criterion=((w**2)/2.0)
        optimizer.zero_grad()
        criterion.sum().backward()
        optimizer.step()
        print(f'w:{w},w.grad:{w.grad}')

def dm03_RMSprop():
    w=torch.tensor([1.2],requires_grad=True,dtype=torch.float32)
    criterion=((w**2)+2)
    optimizer=optim.RMSprop(params=[w],lr=0.01,alpha=0.9)
    for i in range(0,100):
        criterion=((w**2)/2.0)
        optimizer.zero_grad()
        criterion.sum().backward()
        optimizer.step()
        print(f'w:{w},w.grad:{w.grad}')

def dm04_Adam():
    w=torch.tensor([1.2],requires_grad=True,dtype=torch.float32)
    optimizer=optim.Adam(params=[w],lr=0.01,betas=(0.9, 0.999), eps=1e-8)
    #beta1 = 0.9：控制一阶矩，也就是梯度的指数移动平均；beta2 = 0.999：控制二阶矩，也就是梯度平方的指数移动平均。
    for i in range(0,100):
        criterion=((w**2)/2.0)
        optimizer.zero_grad()
        criterion.sum().backward()
        optimizer.step()
        print(f'w:{w},w.grad:{w.grad}')

if __name__=='__main__':
    dm01_momentum()
    dm02_AdaGrad()
    dm03_RMSprop() 