import torch
import torch.nn as nn
def gru_demo():
    gru=nn.GRU(input_size=5,hidden_size=6,num_layers=1)
    input=torch.randn(2,3,5)
    h0=torch.zeros(1,3,6)
    output,hn=gru(input,h0)
    print(f'output:{output},output.shape:{output.shape}')
    print(f'h0:{output},h0.shape:{h0.shape}')
    print(f'GUR:{gru}')



if __name__=='__main__':
    gru_demo()