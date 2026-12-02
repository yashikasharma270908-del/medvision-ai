
from ucimlrepo import fetch_ucirepo
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

heart_disease = fetch_ucirepo(id=45)

X = heart_disease.data.features.copy()
y = heart_disease.data.targets.copy()
df = pd.concat([X, y], axis=1)

df = df.replace(r"^\s*\?\s*$", pd.NA, regex=True)

for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

print("Dataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())
print("\nStatistical Summary:")
print(df.describe())

plt.figure(figsize=(10, 6))
sns.heatmap(df.isnull(), cbar=False, yticklabels=False)
plt.title("Missing Values in Healthcare Dataset")
plt.tight_layout()
plt.show()

numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(12, 8))
sns.heatmap(numeric_df.corr(), cmap="coolwarm", center=0)
plt.title("Healthcare Dataset Correlation Heatmap")
plt.tight_layout()
plt.show()
