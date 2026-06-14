from kurDISTANCE import _elastic
import numpy as np
from typing import Tuple

def dtw(X: np.ndarray, Y: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Computes the Dynamic-Time Warping (DTW) distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features_X,).
        Y (np.ndarray): Second time-series array of shape (n_features_Y,).

    Returns:
        Tuple[float, np.ndarray]: 
            - distance (float): Distance value between X and Y.
            - cost_matrix (np.ndarray): Cost matrix of shape (n_features_X, n_features_Y)
    """
    distance, cost_matrix = _elastic.dtw(X, Y)
    return distance, cost_matrix

def lcss(X: np.ndarray, Y: np.ndarray, eps: float = 0.2) -> Tuple[float, np.ndarray]:
    """
    Computes the Longest Common Subsequence (LCSS) distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features_X,).
        Y (np.ndarray): Second time-series array of shape (n_features_Y,).
        eps (float): Non-negative matching threshold parameter.

    Returns:
        Tuple[float, np.ndarray]: 
            - distance (float): Distance value between X and Y.
            - cost_matrix (np.ndarray): Cost matrix of shape (n_features_X, n_features_Y)
    """
    distance, cost_matrix = _elastic.lcss(X, Y, eps)
    return distance, cost_matrix

def edr(X: np.ndarray, Y: np.ndarray, eps: float = 0.2) -> Tuple[float, np.ndarray]:
    """
    Computes the Edit Distance on Real Sequences (EDR) distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features_X,).
        Y (np.ndarray): Second time-series array of shape (n_features_Y,).
        eps (float): Non-negative matching threshold parameter.
        
    Returns:
        Tuple[float, np.ndarray]: 
            - distance (float): Distance value between X and Y.
            - cost_matrix (np.ndarray): Cost matrix of shape (n_features_X, n_features_Y)
    """
    distance, cost_matrix = _elastic.edr(X, Y, eps)
    return distance, cost_matrix

def erp(X: np.ndarray, Y: np.ndarray, g: float = 0.0) -> Tuple[float, np.ndarray]:
    """
    Computes the Edit Distance with Real Penalty (ERP) distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features_X,).
        Y (np.ndarray): Second time-series array of shape (n_features_Y,).
        g (float): Gap-value parameter.
        
    Returns:
        Tuple[float, np.ndarray]: 
            - distance (float): Distance value between X and Y.
            - cost_matrix (np.ndarray): Cost matrix of shape (n_features_X, n_features_Y)
    """
    distance, cost_matrix = _elastic.erp(X, Y, g)
    return distance, cost_matrix

def msm(X: np.ndarray, Y: np.ndarray, c: float = 1.0) -> Tuple[float, np.ndarray]:
    """
    Computes the Move-Split-Merge (MSM) distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features_X,).
        Y (np.ndarray): Second time-series array of shape (n_features_Y,).
        c (float): Non-negative cost parameter.
        
    Returns:
        Tuple[float, np.ndarray]: 
            - distance (float): Distance value between X and Y.
            - cost_matrix (np.ndarray): Cost matrix of shape (n_features_X, n_features_Y)
    """
    distance, cost_matrix = _elastic.msm(X, Y, c)
    return distance, cost_matrix

def twed(X: np.ndarray, Y: np.ndarray, nu: float = 0.001, lambd: float = 1.0) -> Tuple[float, np.ndarray]:
    """
    Computes the Time Warp Edit Distance (TWED) distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features_X,).
        Y (np.ndarray): Second time-series array of shape (n_features_Y,).
        nu (float): Non-negative stiffness parameter.
        lambd (float): Non-negative constant gap penalty parameter.

    Returns:
        Tuple[float, np.ndarray]: 
            - distance (float): Distance value between X and Y.
            - cost_matrix (np.ndarray): Cost matrix of shape (n_features_X, n_features_Y)
    """
    distance, cost_matrix = _elastic.twed(X, Y, nu, lambd)
    return distance, cost_matrix

def swale(X: np.ndarray, Y: np.ndarray, eps: float = 0.2, p: float = 1.0, r: float = 0.0) -> Tuple[float, np.ndarray]:
    """
    Computes the Sequence Weighted Alignment (SWALE) distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features_X,).
        Y (np.ndarray): Second time-series array of shape (n_features_Y,).
        eps (float): Non-negative matching threshold parameter.
        p (float): Non-negative penalty parameter.
        r (float): Non-negative reward parameter, supposed to be larger than p.

    Returns:
        Tuple[float, np.ndarray]: 
            - distance (float): Distance value between X and Y.
            - cost_matrix (np.ndarray): Cost matrix of shape (n_features_X, n_features_Y)
    """
    distance, cost_matrix = _elastic.swale(X, Y, eps, p, r)
    return distance, cost_matrix

def pairwise_dtw(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Dynamic-Time Warping (DTW) distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _elastic.pairwise_dtw(X)

def pairwise_lcss(X: np.ndarray, eps: float = 0.2) -> np.ndarray:
    """
    Computes the pairwise Longest Common Subsequence (LCSS) distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).
        eps (float): Non-negative matching threshold parameter.

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _elastic.pairwise_lcss(X, eps)

def pairwise_edr(X: np.ndarray, eps: float = 0.2) -> np.ndarray:
    """
    Computes the pairwise Edit Distance on Real Sequences (EDR) distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).
        eps (float): Non-negative matching threshold parameter.
        
    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _elastic.pairwise_edr(X, eps)

def pairwise_erp(X: np.ndarray, g: float = 0.0) -> np.ndarray:
    """
    Computes the pairwise Edit Distance with Real Penalty (ERP) distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).
        g (float): Gap-value parameter.
        
    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _elastic.pairwise_erp(X, g)

def pairwise_msm(X: np.ndarray, c: float = 1.0) -> np.ndarray:
    """
    Computes the pairwise Move-Split-Merge (MSM) distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).
        c (float): Non-negative cost parameter.
        
    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _elastic.pairwise_msm(X, c)

def pairwise_twed(X: np.ndarray, nu: float = 0.001, lambd: float = 1.0) -> np.ndarray:
    """
    Computes the pairwise Time Warp Edit Distance (TWED) distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).
        nu (float): Non-negative stiffness parameter.
        lambd (float): Non-negative constant gap penalty parameter.

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _elastic.pairwise_twed(X, nu, lambd)

def pairwise_swale(X: np.ndarray, eps: float = 0.2, p: float = 1.0, r: float = 0.0) -> np.ndarray:
    """
    Computes the pairwise Sequence Weighted Alignment (SWALE) distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).
        eps (float): Non-negative matching threshold parameter.
        p (float): Non-negative penalty parameter.
        r (float): Non-negative reward parameter, supposed to be larger than p.

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _elastic.pairwise_swale(X, eps, p, r)

def best_path(D: np.ndarray) -> np.ndarray:
    """
    Finds the optimal warping path through an accumulated cost matrix.

    Args:
        D (np.ndarray): Cost matrix of shape (n_samples, n_features).

    Returns:
        np.ndarray: An array of shape (path_length, 2) containing the indices of 
            the optimal alignment path. Each row [i, j] represents a match between 
            X[i] and Y[j].
    """
    return _elastic.best_path(D)