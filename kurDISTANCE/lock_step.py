from kurDISTANCE import _lock_step
import numpy as np
from typing import Optional

def euclidean(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Euclidean distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.euclidean(X, Y)

def manhattan(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Manhattan distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.manhattan(X, Y)

def minkowski(X: np.ndarray, Y: np.ndarray, p: float) -> float:
    """
    Computes the Minkowski distance between two time-series.
    For p=1 it equals the Manhattan distance, 
    and for p=2 it equals the Euclidean distance.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).
        p (float): The order of the norm. Must be greater than or equal to 1.0.

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.minkowski(X, Y, p)

def chebyshev(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Chebyshev distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.chebyshev(X, Y)

def sorensen(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Sorensen distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.sorensen(X, Y)

def gower(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Gower distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.gower(X, Y)

def soergel(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Soergel distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.soergel(X, Y)

def kulczynski(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Kulczynski distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.kulczynski(X, Y)

def canberra(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Canberra distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.canberra(X, Y)

def lorentzian(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Lorentzian distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.lorentzian(X, Y)

def intersection(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Intersection distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.intersection(X, Y)

def wave_hedges(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Wave Hedges distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.wave_hedges(X, Y)

def czekanowski(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Czekanowski distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.czekanowski(X, Y)

def motyka(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Motyka distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.motyka(X, Y)

def tanimoto(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Tanimoto distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.tanimoto(X, Y)

def inner_product(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Inner Product distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.inner_product(X, Y)

def harmonic_mean(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Harmonic Mean distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.harmonic_mean(X, Y)

def kumar_hassebrook(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Kumar-Hassebrook distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.kumar_hassebrook(X, Y)

def jaccard(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Jaccard distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.jaccard(X, Y)

def cosine(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Cosine distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.cosine(X, Y)

def dice(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Dice distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.dice(X, Y)

def fidelity(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Fidelity distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.fidelity(X, Y)

def bhattacharyya(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Bhattacharyya distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.bhattacharyya(X, Y)

def squared_chord(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Squared-chord distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.squared_chord(X, Y)

def hellinger(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Hellinger distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.hellinger(X, Y)

def matusita(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Matusita distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.matusita(X, Y)

def squared_euclidean(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Squared Euclidean distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.squared_euclidean(X, Y)

def clark(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Clark distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.clark(X, Y)

def neyman_chisq(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Neyman chi-square distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.neyman_chisq(X, Y)

def pearson_chisq(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Pearson chi-square distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.pearson_chisq(X, Y)

def squared_chisq(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Squared chi-square distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.squared_chisq(X, Y)

def divergence(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Divergence distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.divergence(X, Y)

def additive_symmetric_chisq(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Additive Symmetric chi-square distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.additive_symmetric_chisq(X, Y)

def probabilistic_symmetric_chisq(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Probabilistic Symmetric chi-square distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.probabilistic_symmetric_chisq(X, Y)

def kullback_leibler(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Kullback-Leibler distance between two time-series.
    Note that values of each time-series are normalized before computation.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.kullback_leibler(X, Y)

def jeffreys(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Jeffreys distance between two time-series.
    Note that values of each time-series are normalized before computation.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.jeffreys(X, Y)

def k_divergence(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the K Divergence distance between two time-series.
    Note that values of each time-series are normalized before computation.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.k_divergence(X, Y)

def topsoe(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Topsoe distance between two time-series.
    Note that values of each time-series are normalized before computation.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.topsoe(X, Y)

def jensen_shannon(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Jensen Shannon distance between two time-series.
    Note that values of each time-series are normalized before computation.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.jensen_shannon(X, Y)

def jensen_difference(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Jensen Difference distance between two time-series.
    Note that values of each time-series are normalized before computation.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.jensen_difference(X, Y)

def vicis_wave_hedges(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Vicis-Wave Hedges distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.vicis_wave_hedges(X, Y)

def emanon_2(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Emanon 2 distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.emanon_2(X, Y)

def emanon_3(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Emanon 3 distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.emanon_3(X, Y)

def emanon_4(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Emanon 4 distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.emanon_4(X, Y)

def max_symmetric_chisq(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Max-Symmetric chi-square distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.max_symmetric_chisq(X, Y)

def min_symmetric_chisq(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Min-Symmetric chi-square distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.min_symmetric_chisq(X, Y)

def taneja(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Taneja distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.taneja(X, Y)

def kumar_johnson(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Kumar-Johnson distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.kumar_johnson(X, Y)

def avg_l1_linf(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Avg(L_1, L_inf) distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.avg_l1_linf(X, Y)

def dissim(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Dissimilarity Metric distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.dissim(X, Y)

def pcc(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Pearson Correlation Coefficient distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.pcc(X, Y)

def acd(X: np.ndarray, Y: np.ndarray, max_lag: Optional[int] = None) -> float:
    """
    Computes the Autocorrelation distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features,).
        Y (np.ndarray): Second time-series array of shape (n_features,).
        max_lag (int): Maximum number of lags. Default is 10 * log_10(n) where n is the number of observations. Will be automatically limited to one less than the number of observations in the series.

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.acd(X, Y, max_lag)

def md(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes the Markovian distance between two time-series.

    Args:
        X (np.ndarray): First time-series array of shape (n_features_X,).
        Y (np.ndarray): Second time-series array of shape (n_features_Y,).

    Returns:
        float: Distance value between X and Y.
    """
    return _lock_step.md(X, Y)

def pairwise_euclidean(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Euclidean distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_euclidean(X)

def pairwise_manhattan(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Manhattan distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_manhattan(X)

def pairwise_minkowski(X: np.ndarray, p: float) -> np.ndarray:
    """
    Computes the pairwise Minkowski distance between all pairs of time-series in the dataset.
    For p=1 it equals the Manhattan distance, 
    and for p=2 it equals the Euclidean distance.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).
        p (float): The order of the norm. Must be greater than or equal to 1.0.

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_minkowski(X, p)

def pairwise_chebyshev(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Chebyshev distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_chebyshev(X)

def pairwise_sorensen(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Sorensen distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_sorensen(X)

def pairwise_gower(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Gower distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_gower(X)

def pairwise_soergel(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Soergel distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_soergel(X)

def pairwise_kulczynski(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Kulczynski distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_kulczynski(X)

def pairwise_canberra(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Canberra distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_canberra(X)

def pairwise_lorentzian(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Lorentzian distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_lorentzian(X)

def pairwise_intersection(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Intersection distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_intersection(X)

def pairwise_wave_hedges(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Wave Hedges distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_wave_hedges(X)

def pairwise_czekanowski(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Czekanowski distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_czekanowski(X)

def pairwise_motyka(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Motyka distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_motyka(X)

def pairwise_tanimoto(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Tanimoto distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_tanimoto(X)

def pairwise_inner_product(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Inner Product distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_inner_product(X)

def pairwise_harmonic_mean(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Harmonic Mean distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_harmonic_mean(X)

def pairwise_kumar_hassebrook(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Kumar-Hassebrook distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_kumar_hassebrook(X)

def pairwise_jaccard(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Jaccard distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_jaccard(X)

def pairwise_cosine(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Cosine distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_cosine(X)

def pairwise_dice(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Dice distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_dice(X)

def pairwise_fidelity(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Fidelity distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_fidelity(X)

def pairwise_bhattacharyya(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Bhattacharyya distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_bhattacharyya(X)

def pairwise_squared_chord(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Squared-chord distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_squared_chord(X)

def pairwise_hellinger(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Hellinger distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_hellinger(X)

def pairwise_matusita(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Matusita distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_matusita(X)

def pairwise_squared_euclidean(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Squared Euclidean distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_squared_euclidean(X)

def pairwise_clark(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Clark distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_clark(X)

def pairwise_neyman_chisq(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Neyman chi-square distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_neyman_chisq(X)

def pairwise_pearson_chisq(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Pearson chi-square distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_pearson_chisq(X)

def pairwise_squared_chisq(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Squared chi-square distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_squared_chisq(X)

def pairwise_divergence(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Divergence distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_divergence(X)

def pairwise_additive_symmetric_chisq(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Additive Symmetric chi-square distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_additive_symmetric_chisq(X)

def pairwise_probabilistic_symmetric_chisq(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Probabilistic Symmetric chi-square distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_probabilistic_symmetric_chisq(X)

def pairwise_kullback_leibler(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Kullback-Leibler distance between all pairs of time-series in the dataset.
    Note that values of each time-series are normalized before computation.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_kullback_leibler(X)

def pairwise_jeffreys(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Jeffreys distance between all pairs of time-series in the dataset.
    Note that values of each time-series are normalized before computation.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_jeffreys(X)

def pairwise_k_divergence(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise K Divergence distance between all pairs of time-series in the dataset.
    Note that values of each time-series are normalized before computation.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_k_divergence(X)

def pairwise_topsoe(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Topsoe distance between all pairs of time-series in the dataset.
    Note that values of each time-series are normalized before computation.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_topsoe(X)

def pairwise_jensen_shannon(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Jensen Shannon distance between all pairs of time-series in the dataset.
    Note that values of each time-series are normalized before computation.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_jensen_shannon(X)

def pairwise_jensen_difference(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Jensen Difference distance between all pairs of time-series in the dataset.
    Note that values of each time-series are normalized before computation.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_jensen_difference(X)

def pairwise_vicis_wave_hedges(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Vicis-Wave Hedges distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_vicis_wave_hedges(X)

def pairwise_emanon_2(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Emanon 2 distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_emanon_2(X)

def pairwise_emanon_3(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Emanon 3 distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_emanon_3(X)

def pairwise_emanon_4(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Emanon 4 distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_emanon_4(X)

def pairwise_max_symmetric_chisq(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Max-Symmetric chi-square distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_max_symmetric_chisq(X)

def pairwise_min_symmetric_chisq(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Min-Symmetric chi-square distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_min_symmetric_chisq(X)

def pairwise_taneja(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Taneja distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_taneja(X)

def pairwise_kumar_johnson(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Kumar-Johnson distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_kumar_johnson(X)

def pairwise_avg_l1_linf(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Avg(L_1, L_inf) distance between all pairs of time-series in the dataset.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_avg_l1_linf(X)

def pairwise_dissim(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Dissimilarity Metric distance between two time-series.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_dissim(X)

def pairwise_pcc(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Pearson Correlation Coefficient distance between two time-series.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_pcc(X)

def pairwise_acd(X: np.ndarray, max_lag: Optional[int] = None) -> np.ndarray:
    """
    Computes the pairwise Autocorrelation distance between two time-series.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).
        max_lag (int): Maximum number of lags. Default is 10 * log_10(n) where n is the number of observations. Will be automatically limited to one less than the number of observations in the series.

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_acd(X, max_lag)

def pairwise_md(X: np.ndarray) -> np.ndarray:
    """
    Computes the pairwise Markovian distance between two time-series.

    Args:
        X (np.ndarray): Dataset of time-series of shape (n_samples, n_features).

    Returns:
        np.ndarray: Distance matrix of shape (n_samples, n_samples).
    """
    return _lock_step.pairwise_md(X)



