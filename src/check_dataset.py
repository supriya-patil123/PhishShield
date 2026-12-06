
import pandas as pd
from scipy.io import arff

# Load the dataset
file_path = "dataset/Training Dataset.arff"

data, metadata = arff.loadarff(file_path)

# Convert dataset into a DataFrame
df = pd.DataFrame(data)

# Display dataset information
print("\nPHISHSHIELD DATASET INFORMATION")
print("--------------------------------")

print("Dataset shape:", df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 records:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum().sum())

print("\nTarget column information:")
print(df["Result"].value_counts())
