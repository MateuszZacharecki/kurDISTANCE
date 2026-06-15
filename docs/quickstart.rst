Quickstart
==========

Here is an example demonstrating how to compute the Dynamic Time Warping (DTW) distance and cost matrix between two 1D NumPy arrays:

.. code-block:: python

    import numpy as np
    from kurDISTANCE import elastic

    x = np.array([0.0, 1.0, 2.0, 1.0, 0.0], dtype=np.float64)
    y = np.array([0.0, 0.0, 1.0, 2.0, 1.0], dtype=np.float64)

    distance, cost_matrix = elastic.dtw(x, y)

    print(f"DTW Distance: {distance}")
    print(f"Cost Matrix:\n{cost_matrix}")

**Expected Output:**

.. code-block:: text

    DTW Distance: 1.0
    Cost Matrix:
    [[0. 0. 1. 5. 6.]
     [1. 1. 0. 1. 1.]
     [5. 5. 1. 0. 1.]
     [6. 6. 1. 1. 0.]
     [6. 6. 2. 5. 1.]]