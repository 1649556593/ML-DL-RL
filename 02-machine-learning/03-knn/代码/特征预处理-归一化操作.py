from sklearn.preprocessing import MinMaxScaler  
#准备数据
x_train=[[90,2,10,40],[60,4,15,45],[75,3,13,46]]
#创建归一化对象
scaler=MinMaxScaler(feature_range=(3,5))
#对数据进行归一化操作
x_train_new=scaler.fit_transform(x_train)
#打印数据
print(f'归一化数据:\n{x_train_new}')