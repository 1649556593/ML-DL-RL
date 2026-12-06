import torch
import jieba
import torch.nn as nn
def dm01():
    text='北京冬奥的进度条已经过半，不少外国运动员在完成自己的比赛后踏上归途。'
    #分词
    words=jieba.lcut(text)
    print(f'分词结果:{words}')
    #创建词嵌入层
    embed=nn.Embedding(len(words),4)
    #获得每个词对象的下标索引
    for i,word in enumerate(words):
        #词索引转成词向量 
        word_vector=embed(torch.tensor(i))
        print(f'词：{word},\t词向量：{word_vector}')

if __name__=='__main__':
    dm01()