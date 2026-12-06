import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import jieba                                                 #分词
from sklearn.feature_extraction.text import CountVectorizer  #词频统计，把评论内容转成词频矩阵
from sklearn.naive_bayes import MultinomialNB                #多项朴素贝叶斯
from sklearn.metrics import accuracy_score
from pathlib import Path
BASE_DIR = Path(__file__).parent
DATA_PATH1 = BASE_DIR.parent / 'data' / '书籍评价.csv'
DATA_PATH2 = BASE_DIR.parent / 'data' / 'stopwords.txt'

df=pd.read_csv(DATA_PATH1,encoding='gbk')
df['labels']=np.where(df['评价']=='好评',1,0)
#print(df)
y=df['labels']

comment_list=[','.join(jieba.lcut(text)) for text in df['内容'].to_numpy()]
# lcut传出参数数据类型是list，为了把list改成字符串使用join函数，将每个list里用，分割开的字符串用，拼接成一个长字符串，传出类型为字符串
print(comment_list)
with open(DATA_PATH2,'r',encoding='utf-8') as src_f:
    stopword_list=src_f.readlines()            #readlines返回参数是列表，其中每一个元素都是str
    stopword_list=[line.strip() for line in stopword_list]      #strip删除字符串开头或者结尾的空白字符
    stopwords_list=list(set(stopword_list))    #set表示创建集合，集合中元素不可重复，list表示把集合转成列表

transfer=CountVectorizer(stop_words=stopword_list)
transfer.fit(comment_list)
x=transfer.transform(comment_list).toarray()
#print(x)
#print(transfer.get_feature_names_out().size)

x_train=x[:10]
y_train=y[:10]
x_test=x[10:]
y_test=y[10:]
estimator=MultinomialNB()
estimator.fit(x_train,y_train)
y_pred=estimator.predict(x_test)
print(f'模型预测结果：{y_pred}')
print(f'准确率:{accuracy_score(y_pred=y_pred,y_true=y_test)}')