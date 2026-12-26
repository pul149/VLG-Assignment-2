import torch
import torch.nn
import math



class RotaryPositionalEmbedding(torch.nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.theta=theta
        self.d_k=d_k
        self.max_seq_len=max_seq_len
        self.device=device

        
        self.Theta=torch.empty(max_seq_len,d_k//2,device=device)
        for i in range(max_seq_len):
            for k in range(d_k//2):
                self.Theta[i,k]=i/theta**(2*k/d_k)

        self.R=torch.zeros(max_seq_len,d_k,d_k,device=device)
        for i in range(max_seq_len):
            for k in range(d_k//2):
                self.R[i,2*k,2*k]=math.cos(self.Theta[i,k])
                self.R[i,2*k,2*k+1]=-math.sin(self.Theta[i,k])
                self.R[i,2*k+1,2*k]=math.sin(self.Theta[i,k])
                self.R[i,2*k+1,2*k+1]=math.cos(self.Theta[i,k])


    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        return torch.einsum("...ij,...j->...i",self.R[token_positions],x)
        