# model.py
import torch
from torch import nn

class MyNet(nn.Module):
    """
    原代码中的 MyNet，稍微改一下构造函数：
    - 支持传入 hidden1/2/3
    - 支持传入 dropout_rate
    """
    def __init__(self, in_put, hidden1=256, hidden2=128, hidden3=16,
                 out_put=1, dropout_rate=0.0):
        super().__init__()
        self.linear1 = nn.Linear(in_put, hidden1)
        self.linear2 = nn.Linear(hidden1, hidden2)
        self.linear3 = nn.Linear(hidden2, hidden3)
        self.linear4 = nn.Linear(hidden3, out_put)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, data):
        x = self.linear1(data)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.linear3(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.linear4(x)
        return x
