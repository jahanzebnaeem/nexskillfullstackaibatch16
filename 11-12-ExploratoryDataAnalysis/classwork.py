import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

data = {
"Student": ["Ali", "Sara", "Hamza", "Ayesha", "Bilal", "Noor"],
"Study_Hours": [1, 2, 3, 4, 5, 6],
"Attendance": [60, 65, 70, 80, 85, 95],
"Exam_Score": [45, 50, 58, 70, 78, 90]
}
df = pd.DataFrame(data)
# print(df)

plt.figure(figsize=(8, 4))
plt.plot(df["Study_Hours"], df["Exam_Score"],
marker="o", label="Exam score")
plt.title("Study Hours vs Exam Score")
plt.xlabel("Study hours")
plt.ylabel("Exam score")
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()
