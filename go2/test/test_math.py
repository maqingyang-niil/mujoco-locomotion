import numpy as np



def random_quat(rng):
    q=rng.normal(size=4)
    return q/np.linalg.norm(q)

