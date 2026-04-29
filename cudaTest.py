import torch
from model import LeNet

#device = torch.device("cuda:0")
#device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#print("使用设备:",device)
import torch
import time

model = LeNet().to('cuda')
x = torch.randn(1024, 1, 28, 28).to('cuda')

# 预热
model(x)

# 真正测速
start = time.time()
for _ in range(100):
    model(x)
print('耗时:', time.time() - start)