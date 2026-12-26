import torch

def layer_norm(x, gamma, beta, eps=1e-5):
    mean=torch.mean(x,dim=-1,keepdim=True)
    var=torch.var(x,dim=-1,keepdim=True,correction=0)
    return ((x-mean)/(torch.sqrt(var+eps)))*gamma+beta
