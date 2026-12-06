from dm08_output import*
#TODO 1.定义整体的Transformer模型架构，初始化：Transformer模型的主要组件
class EncoderDecoder(nn.Module):
    def __init__(self,source_embed,target_embed,encoder_model,decoder_model,generator):
        super().__init__()
        """
        :param source_embed: 编码器的输入嵌入层，包含：词向量 和 位置编码
        :param encoder: 编码器模块
        :param target_embed: 解码器的输入嵌入层，包含：词向量 和 位置编码
        :param decoder: 解码器模块
        :param generator: 输出层，将解码器输出转换为词汇表的概率分布
        """
        #1.定义参数记录上述变量
        self.source_embed=source_embed
        self.target_embed=target_embed
        self.encoder_model=encoder_model
        self.decoder_model=decoder_model
        self.generator=generator
    def forward(self,source_x,target_y,source_mask,target_mask):
        """
        (编码解码器)前向传播函数，Transformer模型的前向传播过程，即：先编码，后解码.
        :param source_x: 编码器的输入，例如：[batch_size, seq_len] → [2, 4]
        :param target_y: 解码器的输入，例如：[batch_size, seq_len] → [2, 4]
        :param source_mask: padding mask机制，防止填充的pad值影响注意力计算，例如：[8, 4, 4]
        :param target_mask: sentence mask机制，防止未来的信息被提前利用.
        :return:模型预测的词汇表的概率分布
        """
        #1.先得到编码器的输出结果
        encoder_result=self.encoder(source_x,source_mask)
        #2.再得到解码器的输出结果
        decoder_result=self.decoder(target_y,encoder_result,source_mask,target_mask)
        #3.将解码器的结果进行输出层处理并输出
        output=self.generator(decoder_result)
        return output
    #得到编码器的输出结果，即编码器的前向传播过程
    def encoder(self,source_x,source_mask):
        """
        得到编码器的输出结果，即：编码器前向传播过程.
        :param source_x: 编码器的输入，[batch_size, seq_len] → [2, 4]
        :param source_mask: 输入序列的掩码，[n_head, seq_len, seq_len] → [2, 4, 4], padding-mask: 防止填充的pad值影响注意力计算
        :return: encoder_output 编码器的输出 → [batch_size, seq_len, d_model] → [2, 4, 512]
        """
        #1.对source_x进行词嵌入处理，转成向量
        embed_x=self.source_embed(source_x)
        #2.通过编码器处理嵌入后的数据
        return self.encoder_model(embed_x,source_mask)
    #得到解码器的输出结果，即解码器的前向传播过程 
    def decoder(self,target_y,encoder_output,source_mask,target_mask):
        """
        得到解码器的输出结果，即：解码器的前向传播过程.
        :param target_y: 解码器的输入，例如：[batch_size, seq_len] → [2, 4]
        :param encoder_output: 编码器的输出结果，[batch_size, seq_len, d_model] → [2, 4, 512]
        :param source_mask: 代表padding mask，防止填充的pad值影响注意力计算结果.
        :param target_mask: 代表sentence mask，防止未来的信息被提前利用(防止偷看未来的词)
        :return: 解码器的输出结果，[batch_size, seq_len, d_model] → [2, 4, 512]
        """
        #1.对target_y进行词嵌入处理转成向量
        embed_y=self.target_embed(target_y)
        #2.通过解码器处理嵌入后的数据
        return self.decoder_model(embed_y,encoder_output,source_mask,target_mask)

#TODO 2.测试Transformer模型架构
def make_model():
    #定义深拷贝工具函数，用于复制模块
    c=copy.deepcopy
    #---------------------------------编码器--------------------------------
    #1.编码器，词嵌入层
    source_embed=Embedding(vocab_size=1000,d_model=512)
    #2.编码器，位置编码层
    source_position=PositionalEncoding(d_model=512,dropout=0.1)
    #3.多头注意力机制->实例化
    self_attn=MultiHeadAttention(embed_dim=512,head=8)
    #4.定义前馈全连接层
    ff=FeedForward(d_model=512,d_ff=2048)
    #5.设计随机失活概率
    dropout_p=0.2
    #6.单个编码层的实例化
    my_encoder_layer=EncoderLayer(d_model=512,self_attn=self_attn,feed_forward=ff,dropout= dropout_p)
    #7.编码器初始化
    my_encoder=Encoder(my_encoder_layer,N=6)

    #---------------------------------解码器--------------------------------
    #1.解码器，词嵌入层
    target_embed=c(source_embed)
    #2.解码器，位置编码层
    target_position=c(source_position)
    #3.多头注意力机制->实例化
    self_attn1=c(self_attn)
    src_attn1=c(self_attn)
    #4.定义前馈全连接层
    ff1=c(ff)
    #5.设计随机失活概率
    dropout_p=0.2
    #6.单个编码层的实例化
    my_decoder_layer=DecoderLayer(d_model=512,self_attn=self_attn1,src_attn=src_attn1,feed_forward=ff1,dropout= dropout_p)
    #7.编码器初始化
    my_decoder=Decoder(my_decoder_layer,N=6) 

    #---------------------------------输出层---------------------------------
    #1.输出层，实例化
    generator=Generator(d_model=512,vocab_size=1000)

    #---------------------------组装完整Transformer--------------------------
    my_transformer=EncoderDecoder(
        nn.Sequential(source_embed,source_position),    #编码器的输入处理链
        nn.Sequential(target_embed,source_position),
        encoder_model=my_encoder,
        decoder_model=my_decoder,
        generator= generator
        )
    #打印模型结果
    #print(my_transformer)
    
    #---------------------------Transformer前向测试---------------------------
    #构建测试输入数据
    source_x=torch.LongTensor([
        [1,2,3,4],
        [5,6,7,8]
    ])
    #构建目标输入数据
    target_y=torch.LongTensor([
        [3,8,6,4],
        [9,6,2,6]
    ])
    #初始化掩码
    source_mask=torch.zeros(8,4,4)
    target_mask=c(source_mask)
    #执行前向传播
    result=my_transformer(source_x,target_y,source_mask,target_mask)
    print(f'result.shape:{result.shape}')
    return result

if __name__=='__main__':
    make_model()

"""
EncoderDecoder(
  (source_embed): Sequential(                           #任务处理链->词嵌入层+位置编码层
    (0): Embedding(
      (embed): Embedding(1000, 512)
    )
    (1): PositionalEncoding(
      (dropout): Dropout(p=0.1, inplace=False)
    )
  )
  (target_embed): Sequential(                           #任务处理链->词嵌入层+位置编码层
    (0): Embedding(
      (embed): Embedding(1000, 512)
    )
    (1): PositionalEncoding(
      (dropout): Dropout(p=0.1, inplace=False)
    )
  )
  (encoder_model): Encoder(                             #编码器
    (layers): ModuleList(
      (0-5): 6 x EncoderLayer(                          #6个编码器层
        (self_attn): MultiHeadAttention(                #单个编码器层多头注意力子层
          (linears): ModuleList(
            (0-3): 4 x Linear(in_features=512, out_features=512, bias=True)         #4个线性层代表QKVO映射
          )
          (dropout): Dropout(p=0.1, inplace=False)
        )
        (feed_forward): FeedForward(                    #单个编码器层前馈全连接子层
          (linear1): Linear(in_features=512, out_features=2048, bias=True)          #2个线性层
          (linear2): Linear(in_features=2048, out_features=512, bias=True)
          (dropout): Dropout(p=0.1, inplace=False)
        )
        (sublayer): ModuleList(                         #单个编码器两个子层连接层
          (0-1): 2 x SublayerConnection(
            (norm): LayerNorm()
            (dropout): Dropout(p=0.2, inplace=False)
          )
        )
      )
    )
    (norm): LayerNorm()                                 #编码器结束后的规范化层
  )
  (decoder_model): Decoder(                             #解码器
    (layers): ModuleList(                               #6个解码器层
      (0-5): 6 x DecoderLayer(                      
        (self_attn): MultiHeadAttention(                #单个解码器层的多头注意力机制层（自注意力机制）
          (linears): ModuleList(                        
            (0-3): 4 x Linear(in_features=512, out_features=512, bias=True)         #4个线性层代表QKVO映射
          )
          (dropout): Dropout(p=0.1, inplace=False)
        )
        (src_attn): MultiHeadAttention(                 #单个解码器层的多头注意力机制层
          (linears): ModuleList(
            (0-3): 4 x Linear(in_features=512, out_features=512, bias=True)         #4个线性层代表QKVO映射
          )
          (dropout): Dropout(p=0.1, inplace=False)
        )
        (feed_forward): FeedForward(                                                #2个线性层
          (linear1): Linear(in_features=512, out_features=2048, bias=True)
          (linear2): Linear(in_features=2048, out_features=512, bias=True)
          (dropout): Dropout(p=0.1, inplace=False)
        )
        (layers): ModuleList(                           #3个子层连接层
          (0-2): 3 x SublayerConnection(
            (norm): LayerNorm()
            (dropout): Dropout(p=0.2, inplace=False)
          )
        )
      )
    )
    (norm): LayerNorm()                                 #解码器结束后的规范化层
  )
  (generator): Generator(                                                           #输出层
    (linear1): Linear(in_features=512, out_features=1000, bias=True)                #1一个线性层
  )
)
""" 