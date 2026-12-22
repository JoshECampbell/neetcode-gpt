import numpy as np
from typing import Tuple, List


class Solution:
    def batch_norm(self, x: List[List[float]], gamma: List[float], beta: List[float],
                   running_mean: List[float], running_var: List[float],
                   momentum: float, eps: float, training: bool) -> Tuple[List[List[float]], List[float], List[float]]:
        # During training: normalize using batch statistics, then update running stats
        # During inference: normalize using running stats (no batch stats needed)
        # Apply affine transform: y = gamma * x_hat + beta
        # Return (y, running_mean, running_var), all rounded to 4 decimals as lists
        x = np.array(x)
        gamma = np.array(gamma)
        beta = np.array(beta)
        running_mean = np.array(running_mean)
        running_var = np.array(running_var)
        x_hat = np.empty_like(x, dtype = float)
        y = np.empty_like(x, dtype = float)
        
        if training:
            batch_mean = np.mean(x, axis = 0)
            var = np.mean((x - np.expand_dims(batch_mean, axis = 0))**2, axis = 0)
            
            for i in range(x.shape[0]):
                x_hat[i,:] = (x[i, :] - batch_mean)/ (np.sqrt(var + eps)) 
            

            running_mean = (1 - momentum) * running_mean + momentum*batch_mean
            running_var = (1- momentum) * running_var + momentum * var
        else:
            for i in range(x.shape[0]):  
                x_hat[i, :] = (x[i, :] - running_mean)/np.sqrt(running_var + eps)

        for i in range(x_hat.shape[0]):
            y[i, :] = gamma * x_hat[i, :] + beta

        return (np.round(y,4).tolist(), np.round(running_mean,4).tolist(), np.round(running_var,4).tolist())
        pass
