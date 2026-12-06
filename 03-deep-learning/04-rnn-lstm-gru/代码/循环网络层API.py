import torch
import torch.nn as nn
# 参1：词向量的维度，就像电影里每一帧画面有128个细节(比如：颜色，动作，表情等)，RNN(你的大脑)每次看到的就是这128个细节。
# 参2：隐藏状态向量维度，你的大脑能记住的剧情信息量有多大，比如说：记住角色关系，前景提要，值越大，能存储的剧情记忆就越多。
# 参3：隐藏层数量，默认是1，
rnn=nn.RNN(input_size=128,hidden_size=256,num_layers=1)
#参1每个句子的词的个数
#参2句子的数量
#参3词向量的维度
x=torch.randn(size=(5,32,128))
#参1隐藏层层数
#参2句子的数量，批量大小，和上述的x一样
#参3隐藏状态向量维度，和上述的hidden_size一样，256维
h0=torch.randn(size=(1,32,256))
#参1：x本次输入，参2：h0上次的隐藏状态 
output,h1=rnn(x,h0)
print(f'output:{output.shape}')
print(f'h1:{h1.shape}')