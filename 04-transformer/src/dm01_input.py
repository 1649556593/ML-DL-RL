import torch 
import torch.nn as nn
import numpy as np
import math
import matplotlib.pyplot as plt
#TODO 1.定义类(模拟词嵌入层),实现输入部分->词嵌入层的功能
class Embedding(nn.Module):
    def __init__(self,vocab_size,d_model):
        """
        该函数目的：初始化参数
        :param vocab_size:词汇表大小(去重后的单词个数)
        :param d_model:词嵌入的维度
        """
        #初始化父类信息
        super().__init__()
        #定义变量
        self.vocab_size=vocab_size
        self.d_model=d_model
        #定义词嵌入层
        self.embed=nn.Embedding(vocab_size,d_model)
    def forward(self,x):
        #将输入单词索引映射为词向量，并乘以根号d_model进行缩放
        return self.embed(x)*math.sqrt(self.d_model)

#TODO 2.测试Embedding(词嵌入层)
def dm01_embedding():
    vocab_size,d_model=1000,512
    my_embed=Embedding(vocab_size,d_model)
    x=torch.tensor([
        [100,2,421,300],        #Embedding输入的是单词索引
        [500,888,578,599]
    ])
    result=my_embed(x)
    print(f'result:{result},result.shape:{result.shape}')

#TODO 3.定义类(模拟位置编码层),实现输入部分->位置编码的功能
class PositionalEncoding(nn.Module):
    def __init__(self,d_model,dropout,max_len=60):
        super().__init__()
        #1.定义dropout层,防止过拟合
        self.dropout=nn.Dropout(p=dropout)
        
        #2.定义pe,用于保存位置编码结果
        pe=torch.zeros(max_len,d_model)#[60个词，512维]
        
        #3.定义1个位置列向量，范围0-max_len-1
        position=torch.arange(0,max_len).unsqueeze(1)#[max_len,1]
        #print(f'position:{position},position.shape:{position.shape}')
        
        #4.定义一个变化矩阵，本质是公式中的1/10000^(2i/d_model)
        #e^(2i*[-(ln(10000.0)/d_model)])
        div_term=torch.exp(torch.arange(0,d_model,2)*(-math.log(10000.0)/d_model))#[1,256]
        #print(f'div_term:{div_term.shape}')
        
        #5.计算三角函数里边的值(通过广播机制)
        position_value=position*div_term
        
        #6.进行pe赋值，偶数位置使用正弦函数(sin)
        pe[:,0::2]=torch.sin(position_value)
        
        #7.进行pe赋值，奇数位置使用余弦函数(cos)
        pe[:,1::2]=torch.cos(position_value)
        
        #8.将pe进行升维，形状[1,60,512]
        pe=pe.unsqueeze(0)
        
        #9.将pe注册到模型缓冲区，利用它不断更新参数
        self.register_buffer('pe',pe)
    #前向传播
    def forward(self,x):
        #X:词向量，形状：[batch_size,seq_len,d_model]这里是[2,4,512]
        #词向量与位置编码相加
        x=x+self.pe[:,:x.size(1)]
        """
        从底层系统的角度看，PyTorch 执行 Dropout 时，并不是真的在“删除”数据，而是生成了一个同样形状的掩码矩阵（Mask），里面全是 0 和 1，然后和原矩阵做逐元素相乘（Element-wise Multiplication）。
        从而忽略原本词的某些特征属性，防止过拟合
        """
        return self.dropout(x)

#TODO 4.测试PositionalEncoding(位置编码层)
def use_position():
    #1.定义词汇表大小与词嵌入维度
    vocab_size,d_model=1000,512
    #2.实例化Embedding层:
    my_embed=Embedding(vocab_size,d_model)
    #3.创建输入张量，形状是:[batch_size,seq_len]
    x=torch.tensor([
        [100,299,378,273],
        [264,275,982,276]
    ])
    #4.计算词向量结果
    embed_x=my_embed(x)
    #5.创建位置编码对象
    my_pe=PositionalEncoding(d_model=d_model,dropout=0.1)
    #6.计算位置编码结果
    position_x=my_pe(embed_x)
    #7.返回结果
    return position_x


#TODO n.测试代码
if __name__=='__main__':
    #1.测试词嵌入
    dm01_embedding()
    #2.测试位置编码
    result=use_position()
    print(f'result:{result},result.shape:{result.shape}')