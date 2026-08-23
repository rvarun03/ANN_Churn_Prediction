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
        scalar
    )

if __name__ == "__main__":
    (
        X_train_tensor,
        X_test_tensor,
        y_train_tensor,
        y_test_tensor,
        scaler
    ) = prepare_data()

    print("\nTRAINING INPUT SHAPE")
    print(X_train_tensor.shape)

    print("\nTESTING INPUT SHAPE")
    print(X_test_tensor.shape)

    print("\nTRAINING TARGET SHAPE")
    print(y_train_tensor.shape)

    print("\nTESTING TARGET SHAPE")
    print(y_test_tensor.shape)

    print("\nFIRST SCALED TRAINING CUSTOMER")
    print(X_train_tensor[0])

    print("\nFIRST TRAINING TARGET")
    print(y_train_tensor[0])