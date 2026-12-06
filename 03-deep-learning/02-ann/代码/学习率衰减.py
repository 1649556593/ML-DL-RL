import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

#等间隔学习率衰减
def dm01():
    lr,epochs,iteration=0.1,200,10
    y_true=torch.tensor([0])
    x=torch.tensor([1.0],dtype=torch.float32)
    w=torch.tensor([1.0],requires_grad=True,dtype=torch.float32)
    optimizer=optim.SGD([w],lr=lr,momentum=0.9)

    scheduler=optim.lr_scheduler.StepLR(optimizer,step_size=50,gamma=0.5)
    lr_list,epoch_list=[],[]

    for epoch in range(epochs):
        epoch_list.append(epoch+1)
        lr_list.append(scheduler.get_last_lr())
        for batch in range(iteration):
            y_pred=w*x
            loss=(y_pred-y_true)**2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
    print(f'epoch_list:{epoch_list}')
    print(f'lr_list:{lr_list}')

    plt.figure(figsize=(4,4))
    plt.plot(epoch_list,lr_list)
    plt.xlabel('epoch')
    plt.ylabel('lr')
    plt.tight_layout()
    plt.show()

#指定间隔学习率衰减
def dm02():
    lr,epochs,iteration=0.1,200,10
    y_true=torch.tensor([0])
    x=torch.tensor([1.0],dtype=torch.float32)
    w=torch.tensor([1.0],requires_grad=True,dtype=torch.float32)
    optimizer=optim.SGD([w],lr=lr,momentum=0.9)

    milestones=[50,125,150]
    scheduler=optim.lr_scheduler.MultiStepLR(optimizer,milestones,gamma=0.5)
    lr_list,epoch_list=[],[]

    for epoch in range(epochs):
        epoch_list.append(epoch+1)
        lr_list.append(scheduler.get_last_lr())
        for batch in range(iteration):
            y_pred=w*x
            loss=(y_pred-y_true)**2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
    print(f'epoch_list:{epoch_list}')
    print(f'lr_list:{lr_list}')

    plt.figure(figsize=(4,4))
    plt.plot(epoch_list,lr_list)
    plt.xlabel('epoch')
    plt.ylabel('lr')
    plt.tight_layout()
    plt.show()

#指数间隔学习率衰减
def dm03():
    #lr新=lr旧*gamma**epoch
    lr,epochs,iteration=0.1,200,10
    y_true=torch.tensor([0])
    x=torch.tensor([1.0],dtype=torch.float32)
    w=torch.tensor([1.0],requires_grad=True,dtype=torch.float32)
    optimizer=optim.SGD([w],lr=lr,momentum=0.9)

    scheduler=optim.lr_scheduler.MultiStepLR(optimizer,gamma=0.95)
    lr_list,epoch_list=[],[]

    for epoch in range(epochs):
        epoch_list.append(epoch+1)
        lr_list.append(scheduler.get_last_lr())
        for batch in range(iteration):
            y_pred=w*x
            loss=(y_pred-y_true)**2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
    print(f'epoch_list:{epoch_list}')
    print(f'lr_list:{lr_list}')

    plt.figure(figsize=(4,4))
    plt.plot(epoch_list,lr_list)
    plt.xlabel('epoch')
    plt.ylabel('lr')
    plt.tight_layout()
    plt.show()


if __name__=='__main__':
    #dm01()
    dm02()
