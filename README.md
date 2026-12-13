<p align="center">
  <img src="images/logo.png" alt="kurDISTANCE logo" width="250px">
</p>

<h1 align="center">kurDISTANCE</h1>

<p align="center">
  <strong>A Python package written in C for computing time-series distance measures.</strong>
</p>

---

**kurDISTANCE** is a high-performance Python package for computing time series distance metrics. The core computational logic is implemented in C to ensure maximum speed and memory efficiency.

The package consists of functions for computing 62 different time-series distance metrics, divided to 3 modules based on their type. Besides applying for two time-series arrays, kurDISTANCE allows the user to compute distances pairwisely for all signals in an input dataset. For elastic measures, user received both distance and cost matrix, which can be input in `best_path` function for finding the optimal warping path.

All elastic and lock-step metrics are implemented and described according to the paper *A Survey on Time-Series Distance Measures*[^1]. Trend-Based Euclidean Distance and proposed Derivative-Based Euclidean Distance are distinguished in the separate module as they are described in my master's thesis *Interpretable time series classification for brain activity*[^2].

## Features

- **Elastic Measures:** Dynamic Time Warping (DTW), Longest Common Subsequence (LCSS), Edit Distance on Real Sequences (EDR), Edit Distance with Real Penalty (ERP), Move-Split-Merge (MSM), Time Warp Edit Distance (TWED), Sequence Weighted Alignment (SWALE), Best Path Extraction.
- **Lock-step Measures:** 
	- **Minkowski:** Euclidean, Manhattan, Minkowski, Chebyshev,
	- **L1:** Sorensen, Gower, Soergel, Kulczynski, Canberra, Lorentzian,
	- **Intersection:** Intersection, Wave Hedges, Czekanowski, Motyka, Tanimoto,
	- **Inner Product:** Inner Product, Harmonic Mean, Kumar-Hassebrook, Jaccard, Cosine, Dice,
	- **Square Chord:** Fidelity, Bhattacharyya, Squared-chord, Hellinger, Matusita,
	- **Squared L2:** Squared Euclidean, Clark, Neyman Chi-Square, Pearson Chi-Square, Squared Chi-Square, Divergence, Additive Symmetric Chi-Square, Probabilistic Symmetric Chi-Square,
	- **Entropy:** Kullback-Leibler, Jeffreys, K Divergence, Topsoe, Jensen Shannon, Jensen Difference,
	- **Vicissitude:** Vicis-Wave Hedges, Emanon 2, Emanon 3, Emanon 4, Max-Symmetric Chi-Square, Min-Symmetric Chi-Square,
	- **Other:**  Dissimilarity Metric (DISSIM), Pearson correlation coefficient (PCC), Autocorrelation Distance (ACD), Markovian Distance (MD).
- **Trend-Based Measures:** Trend-Based Euclidean Distance, Derivative-Based Euclidean Distance.

## Installation

To build and install the package locally from source, clone the repository and run:

```bash
git clone https://github.com/MateuszZacharecki/kurDISTANCE.git
cd kurDISTANCE
pip install .
```
or:
```bash
python setup.py sdist
pip install kurDISTANCE-1.1.0.tar.gz
```

## Quickstart

Here is an example demonstrating how to compute the Dynamic Time Warping (DTW) distance and cost matrix between two 1D NumPy arrays:

```python
import numpy as np
from kurDISTANCE import elastic

x = np.array([0.0, 1.0, 2.0, 1.0, 0.0], dtype=np.float64)
y = np.array([0.0, 0.0, 1.0, 2.0, 1.0], dtype=np.float64)

distance, cost_matrix = elastic.dtw(x, y)

print(f"DTW Distance: {distance}")
print(f"Cost Matrix:\n{cost_matrix}")
```

Cost Matrix:

```text
DTW Distance: 1.0
Warping Path:
[[0. 0. 1. 5. 6.]
 [1. 1. 0. 1. 1.]
 [5. 5. 1. 0. 1.]
 [6. 6. 1. 1. 0.]
 [6. 6. 2. 5. 1.]]
```

## Bibliography

[^1]: J. Paparrizos, H. Li, F. Yang, K. Wu, J. E. D'Hondt, O. Papapetrou, *A Survey on Time-Series Distance Measures*, arXiv:2412.20574, 2024, 1--41.
[^2]: M. Zacharecki, *Interpretowalny model klasyfikacji szeregów czasowych do analizy aktywności mózgu*, Praca magisterska, Wydział Matematyki i Nauk Informacyjnych, Politechnika Warszawska, Warszawa, 2026.
