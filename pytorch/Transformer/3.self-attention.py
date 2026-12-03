import torch
import torch.nn as nn
import math

class SelfAttention(nn.Module):
    
    def __init__(self, d_model):
        super().__init__()
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
    def forward(self, x):
        
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)
        
        d_k = K.size(-1)
        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(d_k)
        
        attention = torch.softmax(
            scores, dim = -1
        )
        
        output = attention @ V
        return output
    
model = SelfAttention(d_model=8)

x = torch.randn(2, 5, 8)
output = model(x)
print(output)