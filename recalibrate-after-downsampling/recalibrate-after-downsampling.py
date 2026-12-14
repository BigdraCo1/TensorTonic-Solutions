import numpy as np

def recalibrate_after_downsampling(p: list, negative_keep_rate: float) -> np.ndarray:
    """
    Returns the corrected probabilities for a model trained after keeping only a fraction of the negatives.
    """
    arr = np.array(p)
    return (arr * negative_keep_rate) / (arr * (negative_keep_rate - 1.0) + 1)
