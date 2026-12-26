import numpy as np

def pca(data: np.ndarray, k: int) -> np.ndarray:
    """
    Perform PCA and return the top k principal components.
    
    Args:
        data: Input array of shape (n_samples, n_features)
        k: Number of principal components to return
    
    Returns:
        Principal components of shape (n_features, k), rounded to 4 decimals.
        Each eigenvector's sign is fixed so its first non-zero element is positive.
    """
    mean=np.mean(data,axis=0)
    std=np.std(data,axis=0)

    X_norm=(data-mean)/(std+1e-5)
    cov=(np.transpose(X_norm)@X_norm)/(data.shape[0]-1)
    evalues,evectors=np.linalg.eig(cov)
    idx=np.argsort(evalues)[::-1]
    V=np.ndarray(shape=(data.shape[1],k))
    for i in range (k):
        V[:,i]=evectors[:,idx[i]]
    
    for i in range (k):
        zero=True
        j=0
        while zero==True and j<data.shape[1]:
            if abs(V[j,i])>1e-10:
                zero=False
                if V[j,i]<0:
                    V[:,i]=-V[:,i]
            j+=1

    return np.round(V,4)        
                    
                

            

                



