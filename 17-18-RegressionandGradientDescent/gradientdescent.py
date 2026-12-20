import numpy as np
import matplotlib.pyplot as plt

# 1. Create sample data: approximately y = 4 + 3x
rng = np.random.default_rng(42)
X_raw = np.linspace(0, 10, 100)
y = 4 + 3 * X_raw + rng.normal(0, 2, 100)