import torch
import torch.nn
import torch.nn.modules
from linear import Linear
from rope import RotaryPositionalEmbedding
from scaled_dot_product_attention import softmax,scaled_dot_product_attention

class MultiHeadSelfAttention(torch.nn.Module):
    def __init__(self,d_model,num_heads,device=None,dtype=None):
        super().__init__()

        self.d_model=d_model
        self.num_heads=num_heads
        self.device=device
        self.dtype=dtype
        self.Wq=Linear(d_model,d_model,device,dtype)
        self.Wk=Linear(d_model,d_model,device,dtype)
        self.Wv=Linear(d_model,d_model,device,dtype)
        self.Wo=Linear(d_model,d_model,device,dtype)
        self.d_k=d_model//num_heads


    def forward(self,x,theta,max_seq_len):
        Q=self.Wq(x)
        K=self.Wk(x)
        V=self.Wv(x)

        Q=Q.reshape(Q.shape[:-1]+(self.num_heads,self.d_k))
        Q=Q.transpose(-3,-2)
        K=K.reshape(K.shape[:-1]+(self.num_heads,self.d_k))
        K=K.transpose(-3,-2)
        V=V.reshape(V.shape[:-1]+(self.num_heads,self.d_k))
        V=V.transpose(-3,-2)
        token_positions=torch.arange(x.shape[-2],device=self.device)
        rope=RotaryPositionalEmbedding(theta,self.d_k,max_seq_len,device=self.device)
        
        Qnew=rope(Q,token_positions)
        Knew=rope(K,token_positions)

        causal_mask=torch.empty(x.shape[-2],x.shape[-2],dtype=torch.bool,device=self.device)
        for i in range(x.shape[-2]):
            for j in range(x.shape[-2]):
                if i<j:
                    causal_mask[i,j]=False
                else:
                    causal_mask[i,j]=True

        output=scaled_dot_product_attention(Qnew,Knew,V,causal_mask)
        output=output.transpose(-3,-2)
        output=output.reshape(output.shape[:-2]+(self.d_model,))
        return self.Wo(output)         


   






