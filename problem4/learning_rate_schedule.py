import math

def lr_scheduler(t,alpha_max,alpha_min,Tw,Tc):
    if t<Tw:
        return t*alpha_max/Tw
    if t>=Tw and t<=Tc:
        return alpha_min+0.5*(1+math.cos(math.pi*(t-Tw)/(Tc-Tw)))*(alpha_max-alpha_min)
    if t>Tc:
        return alpha_min
    