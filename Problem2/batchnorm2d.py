import torch

def batchnorm2d(x, gamma, beta, eps=1e-5):
    mean=torch.mean(x,dim=(0,2,3))
    mean=mean.reshape(1,x.shape[1],1,1)
    var=torch.var(x,dim=(0,2,3),correction=0)
    var=var.reshape(1,x.shape[1],1,1)
    x_normalized=(x-mean)/torch.sqrt(var+eps)

    gamma=gamma.reshape(1,gamma.shape[0],1,1)
    beta=beta.reshape(1,beta.shape[0],1,1)
    return x_normalized*gamma+beta
    
