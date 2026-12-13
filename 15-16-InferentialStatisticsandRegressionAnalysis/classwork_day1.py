import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.DataFrame({
    "area_m2": [50, 60, 70, 80, 90, 100, 110, 120],
    "price_thousands": [120, 145, 160, 180, 205, 220, 245, 260],
})

# Linear regression with one independent variable
X = df[["area_m2"]]
# print(X)
y = df["price_thousands"]
# print(y)
model = LinearRegression()
model.fit(X, y)
print("Intercept:", model.intercept_)
print("Slope:", model.coef_[0])
new_home = pd.DataFrame({"area_m2": [95]})
print(model.predict(new_home))