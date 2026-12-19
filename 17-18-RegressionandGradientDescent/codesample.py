import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.metrics import mean_squared_error, r2_score

# Step 1: Generate sample dataset
np.random.seed(42)

X = np.random.rand(100, 3) * 10

y = (
    5 * X[:, 0]
    + 3 * X[:, 1]
    - 2 * X[:, 2]
    + np.random.randn(100) * 3
)

# Step 2: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 3: Scale features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Step 4: Train Linear Regression (baseline)
linear = LinearRegression()
linear.fit(X_train_scaled, y_train)

# Step 5: Train L1 Regularization (Lasso)
lasso = Lasso(alpha=0.5)
lasso.fit(X_train_scaled, y_train)

# Step 6: Train L2 Regularization (Ridge)
ridge = Ridge(alpha=0.5)
ridge.fit(X_train_scaled, y_train)

# Step 7: Make predictions
linear_pred = linear.predict(X_test_scaled)
lasso_pred = lasso.predict(X_test_scaled)
ridge_pred = ridge.predict(X_test_scaled)

# Step 8: Evaluate models
models = {
    "Linear Regression": linear_pred,
    "L1 - Lasso": lasso_pred,
    "L2 - Ridge": ridge_pred
}

for name, predictions in models.items():
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"\n{name}")
    print("MSE:", round(mse, 2))
    print("R2 Score:", round(r2, 3))

# Step 9: Compare coefficients
coefficient_comparison = pd.DataFrame({
    "Feature": ["X1", "X2", "X3"],
    "Linear": linear.coef_,
    "Lasso (L1)": lasso.coef_,
    "Ridge (L2)": ridge.coef_
})

print("\nCoefficient Comparison:")
print(coefficient_comparison)

# Step 10: Visualize actual vs predicted values
plt.figure(figsize=(9, 5))

plt.scatter(y_test, linear_pred, label="Linear")
plt.scatter(y_test, lasso_pred, label="Lasso")
plt.scatter(y_test, ridge_pred, label="Ridge")

plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("L1 vs L2 vs Linear Regression")
plt.legend()
plt.grid(True)
plt.show()
