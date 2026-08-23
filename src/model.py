import torch
from torch import nn

from prepare_data import prepare_data


class ChurnANN(nn.Module):

    def __init__(self):

        super().__init__()

        #4 i/p layers

        self.input_layer= nn.Linear(
            in_features=4,
            out_features=8
        )

        #8 nuerons -> 4 hidden nuerons  

        self.hidden_layer= nn.Linear(
            in_features=8,
            out_features=4
        )

        # 4 hidden neurons → 1 output
        self.output_layer = nn.Linear(
            in_features=4,
            out_features=1
        )

        self.relu= nn.ReLU()
        self.sigmoid= nn.Sigmoid()

    def forward(self,x):

        x = self.input_layer(x)
        x = self.relu(x)

        x = self.hidden_layer(x)
        x = self.relu(x)

        x = self.output_layer(x)
        prediction = self.sigmoid(x)

        return prediction 

if __name__ == "__main__":

    (
        X_train,
        X_test,
        y_train,
        y_test,
        scaler
    ) = prepare_data()

    model=ChurnANN()

    print("\nMODEL ARCHITECTURE")
    print(model)

    with torch.no_grad():
        predictions=model(X_train)

    print("\nINPUT SHAPE")
    print(X_train.shape)

    print("\nOUTPUT SHAPE")
    print(predictions.shape)

    print("\nFIRST PREDICTED PROBABILITY")
    print(predictions[0])

    print("\nFIRST ACTUAL LABEL")
    print(y_train[0])    