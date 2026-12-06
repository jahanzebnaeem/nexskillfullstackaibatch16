import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import (
    MinMaxScaler,
    StandardScaler,
    RobustScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer
)

from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

print("All libraries imported successfully!")

data = {
    "Student_ID": range(1, 21),

    "Age": [
        20, 21, 22, 23, 20, 24, 22, 21, 25, 23,
        20, 22, 24, 21, 23, 22, 25, 20, 24, 21
    ],

    "Study_Hours": [
        2, 3, 5, 6, 4, 7, 8, 3, 5, 6,
        4, 9, 7, 2, 5, 8, 6, 3, 7, 4
    ],

    "Monthly_Income": [
        30000, 35000, 40000, 45000, 38000,
        50000, 55000, 32000, 42000, 48000,
        37000, 60000, 52000, 31000, 43000,
        58000, 47000, 34000, 53000, 390000
    ],

    "Attendance": [
        85, 90, 75, np.nan, 80, 95, 88, 70, 92, 85,
        np.nan, 96, 78, 65, 89, 91, 83, 72, 94, 87
    ],

    "City": [
        "Lahore", "Karachi", "Islamabad", "Lahore",
        "Karachi", "Lahore", "Islamabad", "Karachi",
        "Lahore", "Islamabad", "Karachi", "Lahore",
        "Islamabad", "Karachi", "Lahore", "Islamabad",
        "Karachi", "Lahore", "Islamabad", "Karachi"
    ],

    "Study_Level": [
        "Beginner", "Intermediate", "Advanced", "Beginner",
        "Intermediate", "Advanced", "Intermediate", "Beginner",
        "Advanced", "Intermediate", "Beginner", "Advanced",
        "Intermediate", "Beginner", "Advanced", "Intermediate",
        "Beginner", "Advanced", "Intermediate", "Beginner"
    ],

    "Study_Mode": [
        "Online", "Campus", "Online", "Campus", "Online",
        "Campus", "Online", "Campus", "Online", "Campus",
        np.nan, "Online", "Campus", "Online", "Campus",
        "Online", "Campus", "Online", "Campus", "Online"
    ],

    "Final_Score": [
        65, 70, 85, 90, 75, 95, 88, 60, 82, 91,
        72, 96, 79, 58, 84, 93, 81, 68, 89, 76
    ]
}

df = pd.DataFrame(data)

df.head()

# # Display first five records
# print(df.head())

# # Dataset dimensions
# print("Shape:", df.shape)

# # Column information
# df.info()

# # Statistical summary
# print(df.describe())

# # Missing values
# print(df.isnull().sum())

# # Feature Engineering: Min-Max Scaling
# scaler = MinMaxScaler()

# df["Study_Hours_MinMax"] = scaler.fit_transform(
#     df[["Study_Hours"]]
# )

# print(df[[
#     "Study_Hours",
#     "Study_Hours_MinMax"
# ]])

# # Feature Engineering: Standardization
# scaler = StandardScaler()

# df["Study_Hours_Standard"] = scaler.fit_transform(
#     df[["Study_Hours"]]
# )

# print(df[[
#     "Study_Hours",
#     "Study_Hours_Standard"
# ]])

# print("Mean:",
#       df["Study_Hours_Standard"].mean())

# print("Standard Deviation:",
#       df["Study_Hours_Standard"].std(ddof=0))

# # Feature Engineering: Robust Scaling
# scaler = RobustScaler()

# df["Income_Robust"] = scaler.fit_transform(
#     df[["Monthly_Income"]]
# )

# print(df[[
#     "Monthly_Income",
#     "Income_Robust"
# ]])

# # Comparison of Scaling Techniques
# income = df[["Monthly_Income"]]

# minmax = MinMaxScaler().fit_transform(income)
# standard = StandardScaler().fit_transform(income)
# robust = RobustScaler().fit_transform(income)

# comparison = pd.DataFrame({
#     "Original": income["Monthly_Income"],
#     "MinMax": minmax.flatten(),
#     "Standard": standard.flatten(),
#     "Robust": robust.flatten()
# })

# print(comparison.round(2))

# comparison.set_index("Original").plot(
#     kind="bar",
#     figsize=(12, 5)
# )

# plt.title("Comparison of Feature Scaling Methods")
# plt.xlabel("Monthly Income")
# plt.ylabel("Scaled Values")
# plt.xticks(rotation=45)
# plt.tight_layout()
# plt.show()

# Feature Engineering: One-Hot Encoding
encoder = OneHotEncoder(
    sparse_output=False,
    handle_unknown="ignore"
)

city_encoded = encoder.fit_transform(
    df[["City"]]
)

city_df = pd.DataFrame(
    city_encoded,
    columns=encoder.get_feature_names_out(["City"])
)

print(city_df.head())