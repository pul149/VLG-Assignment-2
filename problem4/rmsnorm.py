import torch
import torch.nn
import torch.nn.modules

class RMSnorm(torch.nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model=d_model
        self.eps=eps
        self.device=device
        self.dtype=dtype
        self.gain=torch.nn.Parameter(torch.ones(d_model,device=device,dtype=dtype),requires_grad=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor :
        x=x.to(dtype=torch.float32)
        x_squared=x**2
        mean=torch.mean(x_squared,dim=2,keepdim=True)
        rms=torch.sqrt(mean+self.eps)
        return (x/rms*self.gain).to(dtype=self.dtype,)

