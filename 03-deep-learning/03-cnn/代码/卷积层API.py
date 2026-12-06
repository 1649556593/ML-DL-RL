import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path
BASEDIR=Path(__file__).parent
SAVEDIR=BASEDIR.parent /'数据集'/'newimage.png'
DATADIR=BASEDIR.parent /'数据集'/'忧郁蓝发女孩的通勤列车.png'
def dm01():
    #HWC
    img=plt.imread(DATADIR)
    #CHW
    img2=torch.tensor(img,dtype=torch.float)
    img2=img2.permute(2,0,1)
    #一张3通道的941*1672像素的图
    img3=img2.unsqueeze(dim=0)
    print(f'img3:{img3},shape:{img3.shape}')
    #创建卷积层对象，提取特征树
    #参1输入图像通道数，参2输出图像通道数，参3卷积核大小，参4步长，参5填充
    conv=nn.Conv2d(in_channels=3,out_channels=4,kernel_size=3,stride=2,padding=0)
    conv_img=conv(img3)
    print(f'conv_img:{conv_img},shape:{conv_img.shape}')
    #提取特征图
    img4=conv_img[0]
    #CHW->HWC
    img5=img4.permute(1,2,0)
    fig,axes=plt.subplots(2,2,figsize=(10,10))
    feature1=img5[:,:,0].detach().numpy()
    feature2=img5[:,:,1].detach().numpy()
    feature3=img5[:,:,2].detach().numpy()
    feature4=img5[:,:,3].detach().numpy()
    axes[0][0].imshow(feature1)
    axes[0][1].imshow(feature2)
    axes[1][0].imshow(feature3)
    axes[1][1].imshow(feature4)
 
    plt.show()


if __name__=='__main__':
    dm01()