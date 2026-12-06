import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import copy
import matplotlib.pyplot as plt
import seaborn as sns
from dm01_input import *
#TODO 1.测试上三角矩阵
def dm01_test_triu():
    #1.生成一个二维矩阵
    arr=[
        [1,1,1,1,1],
        [2,2,2,2,2],
        [3,3,3,3,3],
        [4,4,4,4,4],
        [5,5,5,5,5],
    ]
    #2.分别测试:k=0,k=1,k=-1的情况：正对角线上移，负对角线下移,triu(m=数组,k=对角线上下移)
    print(np.triu(arr,k=0))
    print(np.triu(arr,k=1))
    print(np.triu(arr,k=-1))

#TODO 2.测试下三角矩阵
def dm02_test_triu(size):
    #1.生成上三角矩阵
    temp=np.triu(m=np.ones((1,size,size)),k=1).astype('uint8')
    print(f'temp:\n:{temp}')
    #2.将上三角矩阵转换成下三角矩阵
    #print(f'{torch.from_numpy(1-temp).shape}')
    return torch.from_numpy(1-temp)

#TODO 3.掩码张量的可视化 
def dm03_test_mask():
    #纵向选当前位置，横向看能看到哪些位置
    plt.figure(figsize=(5,5))
    plt.imshow(dm02_test_triu(size=20)[0])
    #黄色为遮挡，紫色为不遮挡  
    plt.show()

#TODO 4.定义函数进行注意力的计算
def attention(query,key,value,mask=None,dropout=None):
    """
    函数功能：自定义代码，模拟注意力计算
    :param query:查询张量，形状通常是:[batch_size,seq_len,d_model]
    :param key:键张量，形状通常是:[batch_size,seq_len,d_model]
    :param value:值张量，形状通常是:[batch_size,seq_len,d_model]
    :param mask:掩码张量，形状一般和scores匹配
    :param dropout:随机失活，防止过拟合
    :return:
    """
    #1.定义查询张量Q的特征维度
    d_k=query.size(-1)
    #2.计算注意力分数
    #key.transpose(-2,-1)为转置
    scores=torch.matmul(query,key.transpose(-2,-1)/math.sqrt(d_k))
    #3.掩码处理
    if mask is not None:
        #将scores中遮挡的部分设置为极小的数，这样softmax激活后权重接近为0，这样就不能看未来位置的信息
        scores=scores.masked_fill(mask==0,-1e9)
    #4.计算注意力权重
    #dim=-1沿着张量的最后一个维度（最右侧维度）进行 Softmax 归一化计算
    p_attn=F.softmax(scores,dim=-1)
    #5.随机失活
    if dropout is not None:
        p_attn=dropout(p_attn)
    #6.计算最终的注意力输出
    return torch.matmul(p_attn,value),p_attn

#TODO 5.测试注意力机制
def use_attention():
    #获取(词嵌入层结果+位置编码结果)
    position_x=use_position()
    print(f'position_x:{position_x.shape}')
    #因为是自注意力机制，QKV都用同一个张量
    query=key=value=position_x
    #没有掩码调用attention()
    result1,p_attn1=attention(query,key,value)
    print(f'result1:{result1.shape}')
    print(f'p_attn1:{p_attn1.shape}')
    #构造全零掩码张量
    mask=torch.zeros(2,4,4)
    #带掩码调用
    result2,p_attn2=attention(query,key,value,mask)
    print(f'result2:{result2.shape}')
    print(f'p_attn2:{p_attn2.shape}')

#TODO 6.定义一个克隆函数->实现克隆指定的模块N词，返回N哥相同模块的列表
def clones(module,N):
    """
    :param module:要被克隆的模块
    :param N:克隆次数
    :return: 具有N个相同模块的列表
    """
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

#TODO 7.定义函数，实现多头注意力机制->核心：把词向量维度分成N个头，并行计算小维度注意力，增强模型表达能力
class MultiHeadAttention(nn.Module):
    def __init__(self,embed_dim,head,dropout_p=0.1):
    #1.初始化
        super().__init__()
        #1.分头行动，确保能整除
        assert embed_dim%head==0    #只有条件成立代码才会继续向下执行
        #2.计算每个头的词嵌入维度
        self.d_k=embed_dim//head
        self.head=head
        #3.定义4个线性层，前三个负责QKV投影(映射)，最后一个负责：用于输出多头注意力机制的结果
        self.linears=clones(nn.Linear(embed_dim,embed_dim),N=4)
        #4.定义随机失活层
        self.dropout=nn.Dropout(p=dropout_p)
        #5.保存注意力权重用于可视化或分析
        self.attn=None
    #2.前向传播，实现多头注意力计算流程
    def forward(self,query,key,value,mask=None):
        #1.判断是否需要掩码
        #Scores[2,4,4],mask[4,4],unsqueeze之后[1,4,4]
        if mask is not None:
            mask = mask.unsqueeze(0) if mask.dim() == 2 else mask
        #2.获取batch_size的批量大小
        self.batch=query.size(0)
        #3.线性变换QKV->多头注意力计算
        #model(x)表示线性变换,.view表示把输入张量转成[batch_size,seq_len,head,d_k]->[batch_size,head,seq_len,d_k]
        query,key,value=[
            model(x).view(self.batch,-1,self.head,self.d_k).transpose(1,2) 
            for model,x in zip(self.linears,(query,key,value))
        ]
        #4.多头注意力计算
        #x的形状(注意力输出)：[batch_size,head,seq_len,d_k]
        #self.attn注意力权重 [batch_size,head,seq_len,seq_len]
        x,self.attn=attention(query,key,value,mask,self.dropout)
        #5.将多头注意力结果合并
        attn_x=x.transpose(1,2).contiguous().view(self.batch,-1,self.head*self.d_k)
        #6.通过最后一个信息层处理，返回结果
        return self.linears[-1](attn_x)

#TODO 8.测试多头注意力机制
def use_multihead():
    #1.创建多头注意力层对象
    my_attention=MultiHeadAttention(512,8)
    #2.获取位置编码处理后的结果
    position_x=use_position()
    #3.定义遍历，表示QKV因为是自注意力机制，QKV都用同一个张量
    query=key=value=position_x
    #4.创建掩码张量，形状是:[batch_size,seq_len,seq_len]
    mask=torch.zeros(4,4)
    #5.将数据送给模型，获得多头注意力结果
    result=my_attention(query,key,value,mask)
    #6.打印输出形状，要与输入的形状保持一致即[2,4,512]
    print(f'[多头注意力机制]结果:{result}')
    return result

#TODO 9.初始化前馈全连接层(包含两个全连接层)->对注意力的结果进一步加工(强化特征)
class FeedForward(nn.Module):
    def __init__(self,d_model,d_ff,dropout_p=0.1):
        super().__init__()
        #1.第一个全连接层，输入维度d_model,输出维度d_ff
        self.linear1=nn.Linear(d_model,d_ff)
        #2.第二个全连接层，输入维度d_ff,输出维度d_model
        self.linear2=nn.Linear(d_ff,d_model)
        #创建随机失活层
        self.dropout=nn.Dropout(p=dropout_p)
    def forward(self,x):
        #1.通过第一个全连接层
        x=self.linear1(x)
        #2.通过激活函数处理->通过随机失活处理
        x=self.dropout(F.relu(x))
        #3.通过第二个全连接层,映射到d_model维度
        x=self.linear2(x)
        #4.返回结果
        return x

#TODO 10.测试前馈全连接层:先拿到多头注意力层结果，把结果送给前馈全连接层处理
def use_feedforward():
    #1.获取多头注意力结果
    attn_x=use_multihead()
    #2.创建前馈全连接层对象
    my_ff=FeedForward(512,2048)
    #3.将多头注意力层结果，送给前馈全连接层处理
    result=my_ff(attn_x)
    #4.输出结果
    print(f'(前馈全连接层)result:{result.shape}')
    #5.返回结果
    return result

#TODO 11.定义一个规范化层，初始化规范化层(LayerNormalization),用于对张量标准化处理，让模型训练更稳定
class LayerNorm(nn.Module):
    def __init__(self,features,eps=1e-6):
        """
        如果强行把所有层的输出都限制成这种固定的分布，会破坏神经网络原本可能学到的非线性和表达能力
        :param features:词嵌入维度(词向量维度:512)
        :param eps:小常数,防止分母变为0
        """
        super().__init__()
        #1.定义科学系的缩放系数a，初始化为1，形状为:[features]
        #a的作用：对标准化后的数据进行缩放
        self.a=nn.Parameter(torch.ones(features))
        #2.定义可学习的偏置常数b(平移系数)，初始化为0，形状为:[features]
        #b的作用：对标准化后的数据进行平移
        self.b=nn.Parameter(torch.zeros(features))
        #3.定义eps防止分母变为0
        self.eps=eps
    def forward(self,x):
        #1.x的形状：[batch_size,seq_len,d_model]->[2,4,512]
        x_mean=x.mean(-1,keepdim=True)#形状[2,4,512]->[2,4,1]
        #2.计算最后一维的标准差
        x_std=x.std(-1,keepdim=True)
        #3.标准化处理->回顾线性公式:y=kx+b->ax+b
        #std加小常数 避免标准差为0
        return self.a*(x-x_mean)/(x_std+self.eps)+self.b

#TODO 12.测试规范化层->先拿到多头注意力层结果，把结果送给规范化层处理
def use_layer_norm():
    #1.获取前馈全连接层结果
    ff_x=use_feedforward()
    #2.创建规范化层对象
    my_layer_norm=LayerNorm(512)
    #3.将前馈全连接层结果传给规范化层
    result=my_layer_norm(ff_x)
    #4.输出结果
    print(f'(规范化层)result:{result.shape}')


if __name__=='__main__':
    #dm01_test_triu()
    #dm02_test_triu(5)
    #dm03_test_mask()
    #use_attention()
    #use_multihead()
    use_feedforward()