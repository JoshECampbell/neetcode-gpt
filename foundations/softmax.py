import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        # z is a 1D NumPy array of logits
        # Hint: subtract max(z) for numerical stability before computing exp
        # return np.round(your_answer, 4)

        z = z - np.max(z, axis =0)
        ex = np.exp(z)
        res = ex / np.sum(ex, axis = 0, keepdims = True)
        return np.round(res, decimals = 4)
        pass
