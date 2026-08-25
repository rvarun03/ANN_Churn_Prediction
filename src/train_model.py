from pathlib import Path

import torch
from torch import nn

from model import ChurnANN
from prepare_data import prepare_data

torch.manual_seed(42)

(
    X_train,
    X_test,
    y_train,
    y_test,
    scaler
) = prepare_data()

model=ChurnANN()

loss_function = nn.BCELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
) 

# Number of complete training repetitions
number_of_epochs = 500

# Put the model in training mode
model.train()

for epoch in range(number_of_epochs):

    # 1. forward propogation
    predicted_probablities = model(X_train)

    # 2. Calculate losses
    loss = loss_function(
        predicted_probablities,
        y_train
    )

    # 3. Clear gradients from the previous epoch
    optimizer.zero_grad()

    #4. Backward propogation
    loss.backward()

    #5. Update the weights and biases 
    optimizer.step()

    # Display progress every 50 epochs
    if (epoch + 1) % 50 == 0:

        predicted_classes = (
            predicted_probablities >= 0.5
        ).float()

        correct_predictions = (
            predicted_classes == y_train
        ).sum().item()

        training_accuracy = (
            correct_predictions / len(y_train)
        ) * 100

        print(
            f"Epoch: {epoch + 1:03d} | "
            f"Loss: {loss.item():.4f} | "
            f"Training accuracy: {training_accuracy:.2f}%"
        )
