import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Create a curved relationship with random noise
rng = np.random.default_rng(7)
X = np.linspace(-3, 3, 60).reshape(-1, 1)
y = 1.5 * X.ravel()**2 + X.ravel() + rng.normal(0, 5, 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=7
)

degrees = [1, 2, 3, 5, 8, 12]
x_grid = np.linspace(-3, 3, 300).reshape(-1, 1)

plt.figure(figsize=(10, 6))
plt.scatter(X_train, y_train, label="Train data")
plt.scatter(X_test, y_test, marker="x", label="Test data")

for degree in degrees:
    model = make_pipeline(
        PolynomialFeatures(degree, include_bias=False),
        LinearRegression()
    )
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_mse = mean_squared_error(y_train, train_pred)
    test_mse = mean_squared_error(y_test, test_pred)

    print(f"Degree {degree:>2} | Train MSE: {train_mse:7.2f} "
          f"| Test MSE: {test_mse:7.2f}")

    plt.plot(x_grid, model.predict(x_grid), label=f"Degree {degree}")

plt.xlabel("X")
plt.ylabel("y")
plt.title("Polynomial Degree: Underfitting vs Overfitting")
plt.legend()
plt.show()