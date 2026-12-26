import numpy as np

def svd_2x2(A: np.ndarray) -> tuple:
    """
    Compute SVD of a 2x2 matrix.
    
    Args:
        A: 2x2 numpy array
    
    Returns:
        U: 2x2 orthogonal matrix (left singular vectors)
        s: 1D array of singular values
        V: 2x2 matrix (right singular vectors)
    """
    
    AAt=A@A.T
    evalues_aat,evectors_aat=np.linalg.eig(AAt)
    idx_U=np.argsort(evalues_aat)[::-1]
    U=np.ndarray(shape=(2,2))
    U[:,0]=evectors_aat[:,idx_U[0]]
    U[:,1]=evectors_aat[:,idx_U[1]]
    s=np.ndarray(shape=(2,))
    s[0]=np.sqrt(evalues_aat[idx_U[0]])
    s[1]=np.sqrt(evalues_aat[idx_U[1]])
    
    V=np.ndarray(shape=(2,2))
    if s[0]!=0:
        V[:,0]=A.T@U[:,0]/s[0]
        if s[1]!=0:
            V[:,1]=A.T@U[:,1]/s[1]
        else:
            V[:,1]=np.array([-V[1,0],V[0,0]])    
    else:
        V[:,0]=np.array([1,0])
        V[:,1]=np.array([0,1])

        


    singular_values=np.ndarray(shape=(2,))
    singular_values[0]=np.sqrt(evalues_aat[idx_U[0]])
    singular_values[1]=np.sqrt(evalues_aat[idx_U[1]])

    return U,singular_values,V.T