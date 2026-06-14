from kurDISTANCE import _trend_based
import numpy as np

def edt(X: np.ndarray, Y: np.ndarray, lambd: float = 1.1) -> float:
    """
    Computes the Trend-based Euclidean distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).
        lambd (float): Penalty parameter.

    Returns:
        float: Distance value between X and Y.
    """
    return _trend_based.edt(X, Y, lambd)

def edtd(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Derivative-based Euclidean distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _trend_based.edtd(X, Y)

def pairwise_edt(X: np.ndarray, lambd: float = 1.1) -> np.ndarray:
    """
    Computes the pairwise Trend-based Euclidean distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).
        lambd (float): Penalty parameter.

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _trend_based.pairwise_edt(X, lambd)

def pairwise_edtd(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Derivative-based Euclidean distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _trend_based.pairwise_edtd(X)