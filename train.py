# Model training
# based on: ex9_solution.ipynb, ex8_solution.ipynb
# and inspired by: Anastasiou, Nikolaos, Spyros Kondylatos, and Ioannis Papoutsis. 2026. “Wildfire Spread Forecasting with Deep Learning.” IEEE Access 14: 51361-51373. IEEE. https://github.com/Orion-AI-Lab/WildFireSpread/tree/main/train_unet2d.py
# and Milesial. n.d. “Pytorch-UNet.” GitHub Repository. Accessed December 7, 2026. https://github.com/milesial/Pytorch-UNet/train-py

# This file only contains functions. All settings (model, loss, learning rate, epochs, device, ...)
# are chosen in the notebook, combined by config.py passed in as arguments.
#
# Usage:
#   model = UNet_1(n_channels).to(device)
#   criterion = get_loss("bce", pos_weight=None).to(device)
#   optimizer = Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
#   stats = train(model, train_dl, val_dl, optimizer, criterion, num_epochs=50, device=device,
#                 save_path="best_model.pth")
 
# B(batch size) set by dataloader
# H, W (patch height and width) set by Dataset, H = 20, W = 20
# C (channels) set by Dataset --> C = 12 (lat/lon are dropped)
# x of shape (B, 12, 20, 20) and y of shape (B, 20, 20), with B = batch size (32 in the notebook)

#---------------------------------------------------------------------------
# Imports
#---------------------------------------------------------------------------
import numpy as np
import torch
from tqdm.auto import tqdm

#---------------------------------------------------------------------------
# Training step from ex8_solution.ipynb 
# (without accuracy due to the imbalanced data)
#---------------------------------------------------------------------------

def training_step(batch, model, optimizer, criterion, device):
    model.train()
    optimizer.zero_grad()
 
    x, y = batch[0], batch[1]
 
    x = x.to(device)
    y = y.to(device)
 
    y_hat = model(x)                    # forward pass
    loss = criterion(y_hat, y)          # loss calculation
 
    loss.backward()                     # backpropagation of gradients
    optimizer.step()                    # update model parameters
 
    return loss
 

# Training epoch from ex9_solution.ipynb
#---------------------------------------------------------------------------
 
def train_epoch(train_dl, model, optimizer, criterion, device):
 
    losses = []
 
    for batch in tqdm(train_dl, desc='training'):
        loss = training_step(batch, model, optimizer, criterion, device)
        losses.append(loss.item())
 
    # return averaged losses
    return np.mean(losses)

    
#---------------------------------------------------------------------------
# Validation & prediction step from ex9_solution.ipynb
#---------------------------------------------------------------------------
@torch.no_grad()        # we don't need gradients for validation
def prediction_step(batch, model, criterion, device):
    # prediction step code from Exercise 8
    model.eval()
 
    x, y = batch[0], batch[1]
 
    x = x.to(device)
    y = y.to(device)
 
    y_hat = model(x)
    loss = criterion(y_hat, y)
 
    return loss
 
 
def validate_epoch(val_dl, model, criterion, device):
    losses = []
 
    for batch in tqdm(val_dl, desc='validation'):
        loss = prediction_step(batch, model, criterion, device)
        losses.append(loss.item())
 
    # return averaged losses
    return np.mean(losses)
 


#---------------------------------------------------------------------------
# Training function - adapt use num_iters instd. of num_epochs
#---------------------------------------------------------------------------

def train(model, train_dl, val_dl, optimizer, criterion, num_epochs, device, save_path ="best_model.pth"): # num_iters and eval_every instd. of num_epochs
    model.to(device)
    stats = []
    best_val_loss = float("inf")
 
    for epoch in range(1, num_epochs + 1):
 
        train_loss = train_epoch(train_dl, model, optimizer, criterion, device)
 
        val_loss = validate_epoch(val_dl, model, criterion, device)
 
        print(
            f"Epoch {epoch}/{num_epochs} | "
            f"train loss = {train_loss:.4f} | "
            f"val loss = {val_loss:.4f}"
        )
 
        stats.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss)
        })
 
        # save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
 
    return stats