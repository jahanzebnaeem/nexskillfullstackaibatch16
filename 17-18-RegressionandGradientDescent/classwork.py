import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.metrics import mean_squared_error, r2_score

np.random.seed(42)

X = np.random.rand(100, 3) * 10

y = (
    5 * X[:, 0]
    + 3 * X[:, 1]
    - 2 * X[:, 2]
    + np.random.randn(100) * 3
)

# print(X)
# print(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# print(X_train_scaled.shape)
# print(X_test_scaled.shape)

linear = LinearRegression()
linear.fit(X_train_scaled, y_train)

lasso = Lasso(alpha=0.5)
lasso.fit(X_train_scaled, y_train)

ridge = Ridge(alpha=0.5)
ridge.fit(X_train_scaled, y_train)