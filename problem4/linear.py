import torch
import torch.nn
import torch.nn.modules


class Linear(torch.nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.in_features=in_features
        self.out_features=out_features
        self.device=device
        self.dtype=dtype
        Wtemp=torch.empty(out_features,in_features,device=device,dtype=dtype)
        self.W=torch.nn.init.trunc_normal_(Wtemp,mean=0,std=2/(in_features+out_features),a=-6/(in_features+out_features),b=6/(in_features+out_features))
        self.W=torch.nn.Parameter(self.W,requires_grad=True)
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x@(self.W.T)

