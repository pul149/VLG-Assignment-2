import torch
import math

class AdamW(torch.optim.Optimizer):#some help needed in this
    def __init__(self,params,lr=0.001,betas=(0.9,0.999),eps=1e-8,weight_decay=0.01):
        defaults=dict(lr=lr,betas=betas,eps=eps,weight_decay=weight_decay)
        super().__init__(params,defaults)

    @torch.no_grad()
    def step(self,closure=None):
        loss=None
        if closure is not None:
            with torch.enable_grad():
                loss=closure()

        for group in self.param_groups:
            lr=group["lr"]
            beta1,beta2=group["betas"]
            eps=group["eps"]
            weight_decay=group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue

                gradient=p.grad
                state=self.state[p]

                if len(state)==0:
                    state["t"]=0
                    state["m"]=torch.zeros_like(p)
                    state["v"]=torch.zeros_like(p)
                state["t"]+=1
                alpha_t=lr*math.sqrt(1-beta2**state["t"])/(1-beta1**state["t"])

                p-=lr*weight_decay*p

                state["m"]=beta1*state["m"]+(1-beta1)*gradient
                state["v"]=beta2*state["v"]+(1-beta2)*(gradient**2)

                p-=alpha_t*state["m"]/(torch.sqrt(state["v"])+eps)
        return loss