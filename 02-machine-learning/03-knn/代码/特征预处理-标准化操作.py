from sklearn.preprocessing import StandardScaler
#导入数据
x_train=[[90,2,10,40],[60,4,15,45],[75,3,13,46]]
#创建标准化对象
scaler=StandardScaler()
#标准化数据
x_train_new=scaler.fit_transform(x_train)
#打印数据
print(f'标准化数据：\n{x_train_new}')
print(scaler.mean_)
print(scaler.var_)
print(scaler.scale_)