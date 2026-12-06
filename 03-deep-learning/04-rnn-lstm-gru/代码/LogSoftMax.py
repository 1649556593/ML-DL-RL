import torch 
import torch.nn as nn

output=torch.tensor([3.2,5.1,-1.7])
#先softmax后取log
log_softmax=nn.LogSoftmax(dim=0)
log_probs=log_softmax(output)
print(f'计算结果(对数概率):{log_probs}')