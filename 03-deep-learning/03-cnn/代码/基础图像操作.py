import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
BASEDIR=Path(__file__).parent
SAVEDIR=BASEDIR.parent /'数据集'/'newimage.png'
DATADIR=BASEDIR.parent /'数据集'/'忧郁蓝发女孩的通勤列车.png'
def dm01():
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    image1=np.zeros(shape=(200,200,3))
    axes[0].imshow(image1)
    image2=np.full(shape=(200,200,3),fill_value=255)
    axes[1].imshow(image2)
    axes[0].axis('off')
    axes[1].axis('off')
    plt.show()

def dm02():
    image1=plt.imread(DATADIR)
    print(image1.shape)
    plt.imshow(image1)
    plt.axis('off')
    plt.show()
    plt.imsave(SAVEDIR,image1) 



if __name__=='__main__':
    #dm01()
    dm02()