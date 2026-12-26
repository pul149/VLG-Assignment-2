import torch
import torch.nn
import torch.nn.modules
import math

def SiLU(x):
    return x*torch.sigmoid(x)



class SwiGLU(torch.nn.Module):
    def __init__(self,d_model,d_ff,device=None,dtype=None):
        super().__init__()
        self.d_model=d_model
        self.device=device
        self.dtype=dtype
        weight1=torch.empty((d_ff,d_model),device=device,dtype=dtype)
        weight1=torch.nn.init.trunc_normal_(weight1,mean=0,std=math.sqrt(2/(d_model+d_ff)),a=-math.sqrt(18/(d_model+d_ff)),b=math.sqrt(18/(d_model+d_ff)))
        weight3=torch.empty((d_ff,d_model),device=device,dtype=dtype)
        weight3=torch.nn.init.trunc_normal_(weight3,mean=0,std=math.sqrt(2/(d_model+d_ff)),a=-math.sqrt(18/(d_model+d_ff)),b=math.sqrt(18/(d_model+d_ff)))
        weight2=torch.empty((d_model,d_ff),device=device,dtype=dtype)
        weight2=torch.nn.init.trunc_normal_(weight2,mean=0,std=math.sqrt(2/(d_model+d_ff)),a=-math.sqrt(18/(d_model+d_ff)),b=math.sqrt(18/(d_model+d_ff)))
        self.W1=torch.nn.Parameter(weight1,requires_grad=True)
        self.W2=torch.nn.Parameter(weight2,requires_grad=True)
        self.W3=torch.nn.Parameter(weight3,requires_grad=True)

    def forward(self,x):
        x1=x@self.W1.T
        x2=SiLU(x1)
        x3=x2*(x@self.W3.T)
        x4=x3@self.W2.T
        return x4
            