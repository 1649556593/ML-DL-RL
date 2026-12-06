from dm05_encoder import*
import copy
import math
"""
解码器层由三个子层组成
子层1:Masked Multi-Head Attention:掩码多注意力机制层+残差连接+规范化层
子层2:Multihead Attention:多注意力机制层+残差连接+规范化层
子层3:FeedForward,前向传播层(前馈全连接层)+残差连接+规范化层
"""
#TODO 1.定义编码器层
class DecoderLayer(nn.Module):
    def __init__(self,d_model,self_attn,src_attn,feed_forward,dropout=0.1):
        super().__init__()
        """
        :param d_model
        :param self_attn:注意力机制,处理解码器输入序列内部关系,即解码器输入
        :param src_attn:源序列(编码器->解码器)注意力机制
        :param feed_forward:前向传播层强化特征
        :param dropout:随机失活概率
        """
        #1.定义属性
        self.d_model=d_model
        self.self_attn=self_attn
        self.src_attn=src_attn
        self.feed_forward=feed_forward
        #2.定义三个子层连接结构
        self.layers=clones(SublayerConnection(d_model,dropout),N=3)
    def forward(self,x,encoder_output,source_mask,target_mask):
        """
        :param x 解码器输入序列
        :param encoder_output 编码器的输出序列
        :param source_mask 原序列的填充掩码：用于编码器-解码器注意力
        :param target_mask 目标序列的填充掩码：用于自注意力机制
        """
        #1.经过第一个子层->多头自注意力机制层(掩码多头注意力机制)
        x=self.layers[0](x,lambda x:self.self_attn(x,x,x,target_mask))
        #2.经过第二个子层->多头注意力机制层(编码器-解码器)
        x=self.layers[1](x,lambda x:self.src_attn(x,encoder_output,encoder_output,source_mask))
        #3.经过第三个子层->前向传播层
        x=self.layers[2](x,lambda x:self.feed_forward(x))
        return x

#TODO 2.测试编码器层
def use_decoder_layer():
    #1.定义变量，记录解码器输入->Q
    y=torch.LongTensor([
        [1,2,3,4],
        [5,6,7,8]
    ])
    #2.将值传入到Embedding层(词嵌入层)
    my_embed=Embedding(vocab_size=1000,d_model=512)
    embed_y=my_embed(y)
    print(f'[词嵌入层]:{embed_y.shape}')
    #3.将embed_y词嵌入层结果->位置编码
    my_position=PositionalEncoding(d_model=512,dropout=0.1)
    position_y=my_position(embed_y)
    print(f'[位置编码层]:{position_y.shape}')
    #4.创建多头注意力层
    multi_attn=MultiHeadAttention(embed_dim=512,head=8)
    self_attn=copy.deepcopy(multi_attn)
    src_attn=copy.deepcopy(multi_attn)
    #5.创建前向传播层(前馈全连接层)
    ff=FeedForward(512,1024)
    #6.获取编码器的输出结果
    encoder_output=use_encoder()
    #7.定义mask(掩码矩阵)
    source_mask=torch.zeros(4,4)
    target_mask=torch.zeros(4,4)
    #8.实例化解码器层对象
    my_decoder_layer=DecoderLayer(512,self_attn,src_attn,ff)
    #9.输入数据并处理
    result=my_decoder_layer(position_y,encoder_output,source_mask,target_mask)
    #10.打印
    print(f'[解码器层输出结果]:result{result.shape}')

if __name__=='__main__':
    use_decoder_layer()