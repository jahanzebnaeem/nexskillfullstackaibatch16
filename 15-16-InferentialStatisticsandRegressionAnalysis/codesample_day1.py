import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.DataFrame({
    "area_m2": [50, 60, 70, 80, 90, 100, 110, 120],
    "bedrooms": [1, 2, 2, 3, 3, 3, 4, 4],
    "age_years": [20, 15, 18, 10, 8, 5, 3, 1],
    "price_thousands": [120, 145, 160, 180, 205, 220, 245, 260],
})

# Linear regression with one independent variable
X = df[["area_m2"]]
y = df["price_thousands"]
model = LinearRegression()
model.fit(X, y)
print("Intercept:", model.intercept_)
print("Slope:", model.coef_[0])
new_home = pd.DataFrame({"area_m2": [95]})
print(model.predict(new_home))


# Linear regression with multiple independent variables
X = df[["area_m2", "bedrooms", "age_years"]]
y = df["price_thousands"]
model = LinearRegression()
model.fit(X, y)
print("Intercept:", model.intercept_)
print(dict(zip(X.columns, model.coef_)))
new_home = pd.DataFrame({
"area_m2": [95],
"bedrooms": [3],
"age_years": [7]
})
print(model.predict(new_home))