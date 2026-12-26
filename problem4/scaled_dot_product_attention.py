import torch
import math



def softmax(x,dim):
    max=torch.amax(x,dim=dim,keepdim=True)
    e_x=torch.exp(x-max)
    e_x_sum=torch.sum(e_x,dim=dim,keepdim=True)
    return e_x/e_x_sum

def scaled_dot_product_attention(query,key,value,mask=None):
    qkt=(torch.einsum("...qd,...kd->...qk",query,key))/math.sqrt(query.shape[-1])
    if mask is not None:
        for i in range(qkt.shape[-2]):
                for j in range(qkt.shape[-1]):
                    qkt = qkt.masked_fill(~mask, float('-inf'))
                        

    scores=softmax(qkt,-1)
    

    return scores@value            




