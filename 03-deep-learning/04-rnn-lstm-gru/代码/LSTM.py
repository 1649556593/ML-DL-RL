import torch
import torch.nn as nn
def lstm_demo():
    #参1词向量维度，参2隐藏状态维度，参3隐藏层层数，参4是否双向
    lstm=nn.LSTM(input_size=5,hidden_size=6,num_layers=1,batch_first=False)
    #参1seq_len句子的长度，参2批次大小，参3词向量维度
    input=torch.randn(4,3,5)
    #参1LSTM层数，参2批次大小，参3隐藏状态维度
    h0=torch.randn(1,3,6)
    c0=torch.randn(1,3,6)
    output,(hn,cn)=lstm(input,(h0,c0))


    print(f'output:{output},shape:{output.shape}')
    print(f'hn:{hn},shape:{hn.shape}')
    print(f'cn:{cn},shape:{cn.shape}')

if __name__=='__main__':
    lstm_demo()