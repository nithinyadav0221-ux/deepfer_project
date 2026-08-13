import pandas as pd 
data = pd.read_csv("../data/fer2013.csv")

print("Dataset loaded successfully!")
print("Shape:", data.shape)
print("Columns:", data.columns)
print("First row:\n", data.iloc[0])
