from pathlib import Path

import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def prepare_data():

    project_directory= Path(__file__).resolve().parent.parent
    dataset_path= project_directory / "data" / "customer_churn.csv"

    customer_data=pd.read_csv(dataset_path)

    ## INPUT features
    X = customer_data.drop(columns=["churn"])

    ## Target Labels
    y = customer_data["churn"]

    #split labels
    X_train,X_test,y_train,y_test=train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    scalar=StandardScaler()

    X_train_scaled=scalar.fit_transform(X_train)
    X_test_scaled=scalar.transform(X_test)

    ## convert input into tensors

    X_train_tensor=torch.tensor(
        X_train_scaled,
        dtype=torch.float32
    )

    X_test_tensor= torch.tensor(
        X_test_scaled,
        dtype= torch.float32
    )

    y_train_tensor = torch.tensor(
        y_train.to_numpy(),
        dtype=torch.float32
    ).reshape(-1, 1)

    y_test_tensor = torch.tensor(
        y_test.to_numpy(),
        dtype=torch.float32
    ).reshape(-1, 1)


    return (
        X_train_tensor,
        X_test_tensor,
        y_train_tensor,
        y_test_tensor,
        scaler
    )

if __name__ == "__main__":
    (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        scaler
    ) = prepare_data()

    print("Training input shape:", X_train_scaled.shape)
    print("Testing input shape:", X_test_scaled.shape)

    print("\nTraining label distribution:")
    print(y_train.value_counts())

    print("\nTesting label distribution:")
    print(y_test.value_counts())

    print("\nFirst scaled training customer:")
    print(X_train_scaled[0])