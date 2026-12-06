import torch
import torch.nn as nn
def dm01():
    y_true=torch.tensor([[0,1,0],[1,0,0]],dtype=torch.float)
    # y_true=torch.tensor([1,2])
    y_pred=torch.tensor([[0.1,0.8,0.1],[0.2,0.2,0.6]],requires_grad=True,dtype=torch.float)

    criterion=nn.CrossEntropyLoss()
    loss=criterion(input=y_pred,target=y_true)
    print(f'损失值：{loss}')

def dm02():
    y_pred=torch.tensor([0.691,0.563,0.254],requires_grad=True,dtype=torch.float)
    y_true=torch.tensor([0,1,0],dtype=torch.float)

    criterion=nn.BCELoss()
    loss=criterion(input=y_pred,target=y_true)
    print(f'损失：{loss}')

def dm04():
    y_pred=torch.tensor([0.691,0.563,0.254],requires_grad=True,dtype=torch.float)
    y_true=torch.tensor([0.8,1.9,0.7],dtype=torch.float)

    criterion=nn.L1Loss ()
    loss=criterion(input=y_pred,target=y_true)
    print(f'损失：{loss}')

def dm05():
    y_pred=torch.tensor([0.691,0.563,0.254],requires_grad=True,dtype=torch.float)
    y_true=torch.tensor([0.8,1.9,0.7],dtype=torch.float)

    criterion=nn.MSELoss()
    loss=criterion(input=y_pred,target=y_true)
    print(f'损失：{loss}')

def dm06():
    y_pred=torch.tensor([0.691,0.563,0.254],requires_grad=True,dtype=torch.float)
    y_true=torch.tensor([0.8,1.9,0.7],dtype=torch.float)

    criterion=nn.SmoothL1Loss()
    loss=criterion(input=y_pred,target=y_true)
    print(f'损失：{loss}')

if __name__=='__main__':
    #dm01()
    #dm02()
    dm04()
    dm05()
    dm06()
