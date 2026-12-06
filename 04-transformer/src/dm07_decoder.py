from dm06_decoder_layer import *
#TODO 1.定义解码器->把多个解码器层进行堆叠，最后一层加一个规范化层，让输出更稳定
class Decoder(nn.Module):
    def __init__(self, layer,N):
        super().__init__()
        #1.克隆N个解码器层
        self.layers=clones(layer,N)
        #2.定义最终的规范化层
        self.norm=LayerNorm(layer.d_model)
    def forward(self,x,encoder_output,source_mask,target_mask):
        """
        :param x 解码器输入序列
        :param encoder_output 编码器的输出序列
        :param source_mask 原序列的填充掩码：用于编码器-解码器注意力
        :param target_mask 目标序列的填充掩码：用于自注意力机制
        """
        #1.数据经过多个解码器层的处理
        for layer in self.layers:
            x=layer(x,encoder_output,source_mask,target_mask)
        #2.全局规范化，
        return self.norm(x)

#TODO 2.测试编码器
def use_decoder():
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
    layer=DecoderLayer(512,self_attn,src_attn,ff)
    #8.实例化解码器对象
    my_decoder=Decoder(layer,6)
    #9.输入数据并处理
    result=my_decoder(position_y,encoder_output,source_mask,target_mask)
    #10.打印
    print(f'[解码器输出结果]:result{result.shape}')
    return result

if __name__=='__main__':
    use_decoder()