from pathlib import Path

import pandas as pd

project_directory = Path(__file__).resolve().parent.parent

dataset_path = project_directory / "data" / "customer_churn.csv"

customer_data = pd.read_csv(dataset_path)

## Display the first 5 characters
print("\nFIRST FIVE CUSTOMERS")
print(customer_data.head())

# Display the number of rows and columns
print("\nNumber of rows and columns")
print(customer_data.shape)

# Display all column names
print("\nCOLUMN NAMES")
print(customer_data.columns.to_list())

# Display the data type of every column
print("\nDATA TYPES")
print(customer_data.dtypes)

# Check for missing values
print("\nMISSING VALUES")
print(customer_data.isnull().sum())

# Count customers who stayed and left
print("\nCHURN DISTRIBUTION")
print(customer_data["churn"].value_counts())

