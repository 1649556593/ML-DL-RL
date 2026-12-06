from dm07_decoder import*
#TODO 1.定义输出部分，把解码器特征转成最终预测结果
class Generator(nn.Module):
    def __init__(self, d_model,vocab_size):
        super().__init__()
        #1.定义全连接层,封装输入维度到输出维度
        self.linear1=nn.Linear(d_model,vocab_size)
    def forward(self,x):
        #1.线性处理
        x=self.linear1(x)
        #2.log_softmax()函数
        output=F.log_softmax(x,dim=-1)
        return output

#TODO 2.测试输出部分
def use_generate():
    x=use_decoder()
    #实例化输出
    my_generate=Generator(512,1000)
    output=my_generate(x)
    #打印
    print(f'output:{output},output.shape:{output.shape}')
    return output

if __name__=='__main__':
    use_generate()
