import torch
import torch.nn as nn
def dm01():
    t1=torch.randint(0,10,(1,4)).float()
    print(f't1:{t1}')
    linear1=nn.Linear(4,5)
    l1=linear1(t1)
    output=torch.relu(l1)
    print(f'output:{output}')
    dropout=nn.Dropout(p=0.1)
    d1=dropout(output)
    print(f'd1:{d1}')

def dm02():
    input_2d=torch.randn(size=(1,2,3,4))
    print(f'input_2d:{input_2d}')
    #创建bn层
    bn2d=nn.BatchNorm2d(num_features=2,eps=1e-5,momentum=0.1,affine=True)
    output_2d=bn2d(input_2d)
    print(f'output_2d:{output_2d}')

if __name__=='__main__':
    #dm01()
    dm02()