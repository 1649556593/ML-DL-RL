from dm04_encoder_layer import*
#TODO 1.定义编码器对象
class Encoder(nn.Module):
    def __init__(self,layer,N):
        """
        :param layer:单个编码器层
        :param N:编码器层数量
        """
        super().__init__()
        #1.克隆N个编码器层对象
        self.layers=clones(layer,N)
        #2.定义规范化层
        self.norm=LayerNorm(layer.d_model)
    def forward(self,x,mask):
        """
        :param x:输入数据[batch_size,seq_len,d_model]
        :param mask:掩码矩阵[batch_size,seq_len,seq_len]
        :return :
        """
        for layer in self.layers:
            x=layer(x,mask)
        return self.norm(x)

#TODO 2.测试编码器对象
def use_encoder():
    #1.获取数据
    x=use_position()
    #2.构建单个编码器层
    multi_head=MultiHeadAttention(embed_dim=512,head=8)
    feed_forward=FeedForward(d_model=512,d_ff=1024)
    encoder_layer=EncoderLayer(d_model=512,self_attn=multi_head,feed_forward=feed_forward)
    #3.构建掩码矩阵张量
    mask=torch.zeros((4,4))
    #4.创建编码器层对象
    encoder=Encoder(layer=encoder_layer,N=6)
    #5.输入数据和掩码矩阵
    result=encoder(x,mask)
    #print(f'[编码器输出结果]result:{result.shape}')
    return result

if __name__=='__main__':
    use_encoder()