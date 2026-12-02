
from ucimlrepo import fetch_ucirepo
import pandas as pd

heart_disease = fetch_ucirepo(id=45)

X = heart_disease.data.features.copy()
y = heart_disease.data.targets.copy()

df = pd.concat([X, y], axis=1)

print("MEDVISION AI - HEALTHCARE DATA ANALYSIS")
print("=" * 45)
print("Dataset loaded successfully!")
print("Number of rows and columns:", df.shape)
print("\nFirst five records:")
print(df.head())
print("\nColumn names:")
print(df.columns.tolist())
print("\nMissing values:")
print(df.isnull().sum())
