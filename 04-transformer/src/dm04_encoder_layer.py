from dm01_input import*
from dm02_encoder_element import*
from dm03_encoder_sublayer import*
#TODO 1.初始化编码器层
class EncoderLayer(nn.Module):
    def __init__(self,d_model,self_attn,feed_forward,dropout=0.1):
        super().__init__()
        """
        :param d_model: 词嵌入维度，例如：512
        :param self_attn: 多头注意力(对象)
        :param feed_forward: 前馈全连接层(对象)
        :param dropout: 随机失活概率，例如：0.1
        """
        #1.保存子层实例
        self.d_model=d_model
        self.self_attn=self_attn
        self.feed_forward=feed_forward
        #2.克隆 两个子层连接结构
        self.sublayer=clones(SublayerConnection(d_model=d_model,dropout=dropout),N=2)
    def forward(self,x,mask):
        #1.第一层子层连接：自注意力层
        x=self.sublayer[0](x,lambda x:self.self_attn(x,x,x,mask))
        #2.第二层子层连接：前馈全连接层
        x=self.sublayer[1](x,lambda x:self.feed_forward(x))
        return x

#TODO 2.测试编码器层的流程
def use_encoder():
    #1.准备数据
    x=use_position()
    #2.实例化子层对象
    multi_head=MultiHeadAttention(embed_dim=512,head=8)
    feed_forward=FeedForward(d_model=512,d_ff=1024)
    #3.创建编码器层对象
    encoder_layer=EncoderLayer(d_model=512,self_attn=multi_head,feed_forward=feed_forward,dropout=0.1)
    #4.构建掩码张量
    mask=torch.zeros((4,4))
    #5.测试编码器层对象
    result=encoder_layer(x,mask)
    print(f'[编码器层处理结果]result:{result.shape}]')

if __name__=='__main__':
    use_encoder()