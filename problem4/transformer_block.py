import torch
import torch.nn
import torch.nn.modules
from linear import Linear
from rope import RotaryPositionalEmbedding
from scaled_dot_product_attention import softmax,scaled_dot_product_attention
from multihead_self_attention import MultiHeadSelfAttention
from rmsnorm import RMSnorm
from swiglu import SwiGLU

class transformer_block(torch.nn.Module):
    def __init__(self,d_model,num_heads,d_ff,device,dtype):
        super().__init__()
        self.d_model=d_model
        self.num_heads=num_heads
        self.d_ff=d_ff
        self.dtype=dtype
        self.device=device
        self.mha=MultiHeadSelfAttention(self.d_model,self.num_heads,self.device,self.dtype)
        self.norm1=RMSnorm(d_model,device=device,dtype=dtype)
        self.norm2=RMSnorm(d_model,device=device,dtype=dtype)
        self.ffn=SwiGLU(d_model,d_ff,device=device,dtype=dtype)

    def forward(self,x,theta,max_seq_len):
        y=x+self.mha(self.norm1(x),theta,max_seq_len)
        return y+self.ffn(self.norm2(y))
    
