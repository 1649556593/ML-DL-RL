import torch
import torch.nn as nn
def dm_rnn_for_nase():
    rnn=nn.RNN(5,6,1)
    input =torch.randn(1,3,5)
    h0=torch.randn(1,3,6)
    #本次的输出，本次的隐藏状态
    output,hn=rnn(input,h0)
    print(f'output:{output},shape:{output.shape}')
    print(f'h0:{h0},shape:{h0.shape}')
    print(f'rnn:{rnn}')

if __name__=='__main__':
    dm_rnn_for_nase()