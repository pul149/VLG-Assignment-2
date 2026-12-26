import numpy as np


def bn_backward(X, gamma, dY, eps=1e-5):
    mean=np.mean(X, axis=0)
    var=np.var(X,axis=0)
    std=np.sqrt(var+eps)
    x_norm=(X-mean)/std
    dX=gamma/std*(dY-np.mean(dY,axis=0)-x_norm*np.mean(dY*x_norm,axis=0))
    dgamma=0
    dbeta=0
    for i in range(X.shape[0]):
        dgamma+=dY[i,:]*((X[i,:]-mean)/(np.sqrt(var+eps)))
        dbeta+=dY[i,:]

    return dX,dgamma,dbeta  

   
    

    