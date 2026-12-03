import torch
import torch.nn as nn
import math

class MultiHeadAttention(nn.Module):
    
    def __init__(self, d_model, num_heads):
        super().__init__()
        
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        
        self.head_dim = d_model / num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        self.W_o = nn.Linear(d_model, d_model)
        
    def forward(self, x):
        B, L, D = x.shape
        
        H = self.num_heads
        d_h = self.head_dim
        
        q = self.W_q(x)
        k = self.W_k(x)
        v = self.W_v(x)
        
        q = q.view(B, L, H, d_h).transpose(1, 2)
        k = k.view(B, L, H, d_h).transpose(1, 2)
        v = v.view(B, L, H, d_h).transpose(1, 2)
        
        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(d_h)
        attention = torch.softmax(scores, dim = 1)
        
        out = attention @ v
        
        out = out.transpose(1, 2).contiguous()
        out = out.view(B, L, D)