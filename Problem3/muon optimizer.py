import numpy as np

def newtonschulz5(G: np.ndarray, steps=5, eps=1e-7) -> np.ndarray:
    """
    Apply the Newton-Schulz (quintic) iteration for 5 steps to matrix G.
    Args:
        G: 2D NumPy array
        steps: Number of iteration steps (default 5)
        eps: Small constant for stability
    Returns:
        Matrix after Newton-Schulz iteration
    """
    transposed=False
    if G.shape[0]>G.shape[1]:
        G=G.T
        transposed=True
    
    X=G/(np.linalg.norm(G)+eps)
    a=3.4445
    b=-4.7750
    c=2.0315
    

    for i in range (steps):
        A=X@X.T
        X=a*X+(b*A+c*A@A)@X
    if transposed:
        return X.T
    return X    

def muon_update(theta: np.ndarray, grad: np.ndarray, B_prev: np.ndarray, mu: float, lr: float) -> tuple:
    """
    Performs one Muon optimizer update. Returns the updated parameter, new B, and the preconditioned update.
    Args:
        theta: Parameter matrix (2D NumPy array)
        grad: Gradient matrix (same shape)
        B_prev: Previous B matrix (momentum)
        mu: Momentum factor (0 <= mu < 1)
        lr: Learning rate (step size)
    Returns:
        theta_new: Updated parameter matrix
        B_new: Updated B matrix
        O: Preconditioned update
    """
    # Step 1: Compute B_t
    B_new=mu*B_prev+grad
    # Step 2: Precondition with Newton-Schulz5
    O=newtonschulz5(B_new)
    # Step 3: Update theta
    theta_new=theta-lr*O

    return theta_new,B_new,O
    