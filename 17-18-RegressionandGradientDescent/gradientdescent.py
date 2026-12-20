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

# 4. Batch Gradient Descent
for epoch in range(epochs):
    # Predict
    y_pred = w * X + b

    # Calculate errors and cost
    errors = y_pred - y
    cost = np.sum(errors ** 2) / (2 * m)
    loss_history.append(cost)

    # Calculate gradients
    dw = np.sum(errors * X) / m
    db = np.sum(errors) / m

    # Update parameters
    w = w - learning_rate * dw
    b = b - learning_rate * db

print("Learned weight:", round(w, 3))
print("Learned bias:", round(b, 3))
print("Final cost:", round(loss_history[-1], 3))

# 5. Plot cost reduction
plt.plot(loss_history)
plt.xlabel("Iteration")
plt.ylabel("Cost")
plt.title("Batch Gradient Descent — Loss Curve")
plt.show()

# 6. Plot fitted line against observations
plt.scatter(X_raw, y, label="Observed data")
X_scaled = (X_raw - x_mean) / x_std
plt.plot(X_raw, w * X_scaled + b, label="Learned line")
plt.xlabel("X")
plt.ylabel("y")
plt.title("Linear Regression Trained from Scratch")
plt.legend()
plt.show()

# 7. Experiment with different learning rates
learning_rates = [0.001, 0.05, 0.5]
plt.figure(figsize=(9, 5))

for lr in learning_rates:
    w, b = 0.0, 0.0
    losses = []

    for epoch in range(300):
        pred = w * X + b
        error = pred - y
        dw = np.mean(error * X)
        db = np.mean(error)

        cost = np.mean(error ** 2) / 2
        losses.append(cost)

        w -= lr * dw
        b -= lr * db

    plt.plot(losses, label=f"Learning rate = {lr}")
    print(f"lr={lr}: final cost={losses[-1]:.3f}")

plt.xlabel("Iteration")
plt.ylabel("Cost")
plt.title("Effect of Learning Rate")
plt.legend()
plt.show()

# 8. Compare batch, stochastic, and mini-batch gradient descent
def train_gradient_descent(X, y, method="batch",
                           lr=0.05, epochs=100,
                           batch_size=16, seed=42):
    rng = np.random.default_rng(seed)
    w, b = 0.0, 0.0
    m = len(X)
    losses = []
    updates_per_epoch = []

    for epoch in range(epochs):
        order = rng.permutation(m)

        if method == "batch":
            batches = [order]
        elif method == "sgd":
            batches = [order[i:i+1] for i in range(m)]
        elif method == "mini-batch":
            batches = [
                order[i:i+batch_size]
                for i in range(0, m, batch_size)
            ]
        else:
            raise ValueError("Choose batch, sgd, or mini-batch")

        for idx in batches:
            xb = X[idx]
            yb = y[idx]
            error = w * xb + b - yb

            dw = np.mean(error * xb)
            db = np.mean(error)

            w -= lr * dw
            b -= lr * db

        updates_per_epoch.append(len(batches))
        epoch_cost = np.mean((w * X + b - y) ** 2) / 2
        losses.append(epoch_cost)

    return w, b, losses, updates_per_epoch

for method in ["batch", "sgd", "mini-batch"]:
    w, b, losses, updates = train_gradient_descent(
        X, y, method=method, lr=0.05, epochs=100, batch_size=16
    )
    print(method,
          "| final cost:", round(losses[-1], 3),
          "| updates per epoch:", updates[0])