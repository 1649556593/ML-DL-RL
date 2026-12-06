from dm02_encoder_element import*
from dm01_input import*
#TODO 1.初始化子层连接结构，核心是:残差连接+规范化层，让模型训练更稳定，避免梯度消失或者爆炸
class SublayerConnection(nn.Module):
    def __init__(self,d_model,dropout=0.1):
        """
        :param d_model:输入维度即词向量维度
        :param dropout:随机失活概率
        """
        super().__init__()
        #1.定义规范化层
        self.norm=LayerNorm(d_model)
        #2.定义随机失活层
        self.dropout=nn.Dropout(dropout)
    def forward(self,x,sublayer):
        """
        :param x:输入张量,形状一般数：[batch_size,seq_len,d_model]->[64,20,512]
        :param sublayer:输入的子层对象，如多头注意力子层，前馈全连接子层
        :return:
        """
        return x+self.dropout(self.norm(sublayer(x)))

#TODO 2.测试子层连接结构->多头注意力子层
def use_sublayer1():
    """
    测试子层连接结构完整流程：
        1.准备输入数据
        2.实例化子层连接结构
        3.定义子层函数 
        4.通过子层连接处理输入，验证残差连接和规范化效果
    """
    #1.准备输入数据
    x=use_position()
    #2.实例化子层连接结构
    sublayer_conn=SublayerConnection(d_model=512)
    #3.定义子层函数
    #方法一
    """
    def sublayer(x):
        #创建多头注意力对象
        multi_attn=MultiHeadAttention(d_model=512,h=8)
        #计算注意力并返回，因为是自注意力所以Q=K=V
        return multi_attn(x,x,x)
    result=sublayer_conn(x,sublayer)
    """
    #方法二
    result=sublayer_conn(x,lambda x:MultiHeadAttention(embed_dim=512,head=8)(x,x,x))
    print(f'[多头注意力子层]处理结果:{result.shape}')

#TODO 3.测试子层连接结构->前馈全连接子层
def use_sublayer2():
    x=use_position()
    sublayer_conn=SublayerConnection(d_model=512)
    result=sublayer_conn(x,lambda x:FeedForward(d_model=512,d_ff=1024)(x))
    print(f'[前馈全连接子层]处理结果:{result.shape}')

if __name__=='__main__':
    use_sublayer1()
    use_sublayer2()
