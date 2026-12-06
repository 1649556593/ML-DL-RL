import torch
import jieba
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import time
from pathlib import Path
BASEDIR=Path(__file__).parent.parent
DATADIR=BASEDIR/'data'/'jaychou_lyrics.txt'
MODELDIR=BASEDIR/'model'/'textmodel.pth'
BATCH_SIZE=8
EPOCHS=10

#TODO 1.获取数据，进行分词获取词表
def build_vocab():
    unique_words,all_words=[],[]
    #遍历数据集获得每行文本
    for line in open(DATADIR,'r',encoding='utf-8'):
        #对每行文本进行分词
        words=jieba.lcut(line)
        #所有分词结果记录到all_words中
        all_words.append(words)
        #去重后把每个词添加到unique_words中
        for word in words:
            if word not in unique_words:
                unique_words.append(word)
    word_count=len(unique_words)
    #构建词表
    word_to_index={word:i for i,word,in enumerate(unique_words)}
    corpus_idx=[]
    #遍历没一行歌词的分词结果，把每个词转换成下标序列
    for words in all_words:
        tmp=[]
        for word in words:
            tmp.append(word_to_index[word])
        #每一句歌词结束后加空格对应的下标作为分隔
        tmp.append(word_to_index[' '])
        #将转换为下标后的歌词加到corpus_idx里
        corpus_idx.extend(tmp)
    return unique_words,word_to_index,word_count,corpus_idx

#TODO 2.数据预处理，构建数据集
class LyricsDataset(torch.utils.data.Dataset):
    def __init__(self,corpus_idx,num_chars):
        #文档数据中词的索引
        self.corpus_idx=corpus_idx
        #每个句子中词的个数
        self.num_chars=num_chars
        #文档数据中词的数量，不去重
        self.word_count=len(self.corpus_idx)
        #采取不重叠的方式预测，12345预测23456，678910预测7891011
        self.number=self.word_count//self.num_chars
    #当使用len(obj)时，自动调用此方法
    def __len__(self):
        return self.number
    def __getitem__(self,idx):
        #确保索引start在合法范围内避免越界
        start=min(max(idx,0),self.word_count-self.num_chars-1)
        #计算当前样本的结束索引
        end=start+self.num_chars
        #输入值，从文档中取出start~end的索引的词->作为x
        x=self.corpus_idx[start:end]
        #从文档中取出start+1~end+1的索引的词->作为y
        y=self.corpus_idx[start+1:end+1] 
        return torch.tensor(x),torch.tensor(y)

#TODO 3.搭建神经网络
class TextGenerator(nn.Module):
    def __init__(self,unique_word_count):
        super().__init__()
        #搭建词嵌入层
        self.ebd=nn.Embedding(unique_word_count,embedding_dim=128)
        #循环网络层：词向量维度128，隐藏层维度256，网络层数1
        self.rnn=nn.RNN(128,256,1)
        #全连接层
        self.out=nn.Linear(256,unique_word_count)
    
    def forward(self,inputs,hidden):
        #初始化词嵌入层
        embd=self.ebd(inputs)
        #embd格式：(batch句子的数量，句子的长度，词向量维度)
        #rnn处理
        #rnn格式:(句子的长度，batch句子的数量，隐藏层维度)
        output,hidden=self.rnn(embd.transpose(0,1),hidden)
        #全连接，输入内容必须是二维数据，即词的数量*词的维度
        #输入维度：(seq_len句子数量*batch,词向量维度256)
        #输出维度：(seq_len句子数量*batch,词表中词的个数)
        output=self.out(output.reshape(shape=(-1,output.shape[-1])))
        return output,hidden
 
    #隐藏层的初始化方法
    def init_hidden(self,bs):
        #隐藏层初始化:[网络层数,batch,隐藏层向量维度]
        return torch.zeros(1,bs,256)

#TODO 4.构建训练函数
def train_model():
    unique_words,word_to_index,unique_word_count,corpus_idx=build_vocab()
    lyrics=LyricsDataset(corpus_idx,num_chars=32)
    model=TextGenerator(unique_word_count)
    lyrics_dataloader=DataLoader(lyrics,batch_size=5,shuffle=True)
    #定义损失函数
    criterion=nn.CrossEntropyLoss()
    #定义优化器
    optimizer=optim.Adam(model.parameters(),lr=0.0001)
    epochs=10
    for epoch in range(epochs):
        start,iter_num,total_loss=time.time(),0,0.0
        for x,y in lyrics_dataloader:
            hidden=model.init_hidden(5)
            #模型计算
            output,hidden=model(x,hidden)
            # y的形状：（batch 批次数, seq_len 句子长度, 词向量维度） → 转成一维向量 → 每个词的下标索引
            # output形状为：（seq_len, batch, 词向量维度）
            y=torch.transpose(y,0,1).reshape(shape=(-1,))
            loss=criterion(output,y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss+=loss.item()
            iter_num+=1  
        print(f'第{epoch+1}轮训练平均损失:{total_loss/iter_num:.4f},耗时:{time.time()-start:.4f}s')
    torch.save(model.state_dict(),MODELDIR)

#TODO 5.测试模型
def evaluate_model(start_word,sentence_length):
    unique_words,word_to_index,unique_word_count,corpus_idx=build_vocab()
    model=TextGenerator(unique_word_count)
    model.load_state_dict(torch.load(MODELDIR))
    hidden=model.init_hidden(1)
    word_idx=word_to_index[start_word]
    #定义列表存放产生的词的索引
    generate_setence=[word_idx]
    for i in range(sentence_length):
        output,hidden=model(torch.tensor([[word_idx]]),hidden)
        word_idx=torch.argmax(output).item()
        generate_setence.append(word_idx)
    #words=[]
    # for idx in generate_setence:
    #     words.append(unique_words[idx])
    # print(words)
    for idx in generate_setence:
        if unique_words[idx]!=' ':
            print(unique_words[idx],end='')


if __name__=='__main__':
    """
    unique_words,word_to_index,word_count,corpus_idx=build_vocab()
    print(f'词的数量：{word_count}')
    print(f'去重后的词：{unique_words}')
    print(f'每个词的索引：{word_to_index}')
    print(f'文档中每个词的索引:{corpus_idx}')
    dataset=LyricsDataset(corpus_idx,num_chars=5)
    x,y=dataset[1]
    print(f'输入值:{x}')
    print(f'目标值:{y}')
    model=TextGenerator(word_count)
    for name,parameter in model.named_parameters():
        print(f'参数名称:{name},参数维度:{parameter.shape}')
    """
    #train_model()
    evaluate_model('星星',sentence_length=50)