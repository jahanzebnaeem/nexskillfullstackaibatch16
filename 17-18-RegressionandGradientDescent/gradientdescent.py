import numpy as np
import matplotlib.pyplot as plt

# 1. Create sample data: approximately y = 4 + 3x
rng = np.random.default_rng(42)
X_raw = np.linspace(0, 10, 100)
y = 4 + 3 * X_raw + rng.normal(0, 2, 100)

# 2. Standardize X to make gradient descent easier to optimize
x_mean = X_raw.mean()
x_std = X_raw.std()
X = (X_raw - x_mean) / x_std

# 3. Initialize parameters and hyperparameters
w = 0.0
b = 0.0
learning_rate = 0.05
epochs = 1000
m = len(X)
loss_history = []

