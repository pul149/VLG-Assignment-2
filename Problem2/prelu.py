import numpy as np

def prelu_forward(x: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    """
    Implements the forward pass of PReLU.
    Args:
        x: Input array of any shape
        alpha: Slope parameter for negative values (default: 0.25)
    Returns:
        np.ndarray: PReLU activation output, same shape as x
    """
    shape=x.shape
    ans=np.zeros(shape)
    for idx,element in np.ndenumerate(x):
        if element>=0:
            ans[idx]=element
        elif element<0:
            ans[idx]=element*alpha

    return ans        





    


def prelu_backward(x: np.ndarray, alpha: float, grad_output: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Implements the backward pass of PReLU, computing gradients for both x and alpha.
    Args:
        x: Original input from forward pass
        alpha: Slope parameter used in forward pass
        grad_output: Upstream gradient, same shape as x
    Returns:
        grad_x: Gradient w.r.t. input x, same shape as x
        grad_alpha: Gradient w.r.t. alpha (scalar, summed over all elements)
    """
    grad_x=np.ndarray(x.shape)
    grad_alpha=0
    for idx,element in np.ndenumerate(x):
        if element>0:
            grad_x[idx]=grad_output[idx]
        else:
            grad_x[idx]=grad_output[idx]*alpha
            grad_alpha+=grad_output[idx]*element
    return grad_x,grad_alpha