import numpy as np
from kurDISTANCE import elastic
from kurDISTANCE import trend_based as td

x = np.array([0.0, 1.0, 2.0, 1.0, 0.0], dtype=np.float64)
y = np.array([0.0, 0.0, 1.0, 2.0, 1.0], dtype=np.float64)

distance, cost_matrix = elastic.dtw(x, y)

print(f"DTW Distance: {distance}")
print(f"Cost Matrix:\n{cost_matrix}")

path = elastic.best_path(cost_matrix)
print(f"Best Path:{path}")

df = np.array([[0.0, 0.0, 1.0, 5.0, 6.0],
                [1.0, 1.0, 0.0, 1.0, 1.0],
                [5.0, 5.0, 1.0, 0.0, 1.0],
                [6.0, 6.0, 1.0, 1.0, 0.0],
                [6.0, 6.0, 2.0, 5.0, 1.0]])

print(f"Distance Matrix: {td.pairwise_edtd(df)}")
