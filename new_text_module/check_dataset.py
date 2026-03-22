import pandas as pd

# Load dataset
df = pd.read_csv("data/simple_text_dataset.csv")

# Basic checks
print("Columns:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())

print("\nLabel distribution:")
print(df['label'].value_counts())
