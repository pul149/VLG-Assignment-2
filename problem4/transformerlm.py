import torch
import torch.nn
from embedding import Embedding
from linear import Linear
from transformer_block import transformer_block
from rmsnorm import RMSnorm


class TransformerLM(torch.nn.Module):
    def __init__(self,vocab_size,context_length,d_model,num_layers,num_heads,d_ff,theta,device=None,dtype=None):
        super().__init__()
        self.vocab_size=vocab_size
        self.context_length=context_length
        self.d_model=d_model
        self.num_layers=num_layers
        self.num_heads=num_heads
        self.d_ff=d_ff
        self.theta=theta
        self.device=device
        self.dtype=dtype

        self.embedding=Embedding(num_embeddings=vocab_size,embedding_dim=d_model,device=device,dtype=dtype)

        self.layers=torch.nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(transformer_block(d_model,num_heads,d_ff,device,dtype))
        

        self.norm=RMSnorm(d_model,device=device,dtype=dtype)


        self.final_linear=Linear(d_model,vocab_size,device=device,dtype=dtype)


    def forward(self,x):
        x=self.embedding(x)


        for layer in self.layers:
            x=layer(x,self.theta,self.context_length)

        x=self.norm(x)

        return self.final_linear(x)
        