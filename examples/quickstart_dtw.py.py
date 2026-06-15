import numpy as np
from kurDISTANCE import elastic

x = np.array([0.0, 1.0, 2.0, 1.0, 0.0], dtype=np.float64)
y = np.array([0.0, 0.0, 1.0, 2.0, 1.0], dtype=np.float64)

distance, cost_matrix = elastic.dtw(x, y)

print(f"DTW Distance: {distance}")
print(f"Cost Matrix:\n{cost_matrix}")