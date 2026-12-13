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
import os
import time

import numpy as np
import torch
from tqdm.auto import tqdm


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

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
 

# Training iterations (inst. of epochs as in ex9_solution.ipynb)
#---------------------------------------------------------------------------
 
def infinite(dl):
    """Go through the DataLoader again and again (reshuffled on every pass), so training can run for any number of iterations."""
    while True:
        for batch in dl:
            yield batch
 
 
def train_iterations(batches, n_iters, model, optimizer, criterion, device):
 
    losses = []
 
    for _ in tqdm(range(n_iters), desc='training', mininterval=1.0, leave=False):
        loss = training_step(next(batches), model, optimizer, criterion, device)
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
 
 
def validate(val_dl, model, criterion, device):
    losses = []
 
    for batch in tqdm(val_dl, desc='validation', mininterval=1.0, leave=False):
        loss = prediction_step(batch, model, criterion, device)
        losses.append(loss.item())
 
    # return averaged losses
    return np.mean(losses)
 
 
#---------------------------------------------------------------------------
# Inference time
#---------------------------------------------------------------------------
@torch.no_grad()
def inference_time(model, dl, device):
    """Average forward-pass time in ms per sample (data loading not included)."""
    model.eval()
    x0 = next(iter(dl))[0].to(device)
    model(x0)                                      # warm-up: the first call includes one-time setup
    _sync(device)
 
    total, n = 0.0, 0
    for batch in dl:
        x = batch[0].to(device)
        _sync(device)
        t0 = time.perf_counter()
        model(x)
        _sync(device)
        total += time.perf_counter() - t0
        n += x.shape[0]
    return 1000 * total / n

#---------------------------------------------------------------------------
# Training function
#---------------------------------------------------------------------------

def train(model, train_dl, val_dl, optimizer, criterion, num_iters, eval_every, device, save_dir ="checkpoints"): # num_iters and eval_every instd. of num_epochs
    model.to(device)
    os.makedirs(save_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_dir, "iter0.pth"))

    batches = infinite(train_dl)
    stats = []
    done = 0
 
    while done < num_iters:
        n = min(eval_every, num_iters - done)      # the last interval can be shorter
 
        _sync(device); t0 = time.perf_counter()
        train_loss = train_iterations(batches, n, model, optimizer, criterion, device)
        _sync(device); t1 = time.perf_counter()
        val_loss = validate(val_dl, model, criterion, device)
        _sync(device); t2 = time.perf_counter()
        done += n
 
        print(
            f"Iteration {done}/{num_iters} ({done / len(train_dl):.1f} epochs) | "
            f"train loss = {train_loss:.4f} | "
            f"val loss = {val_loss:.4f} | "
            f"time: train {t1 - t0:.1f} s, val {t2 - t1:.1f} s"
        )
 
        stats.append({
            "iter": done,
            "epochs_seen": done / len(train_dl),   # how many passes over this training set the model has seen
            "train_loss": float(train_loss),       # mean over the iterations since the previous validation
            "val_loss": float(val_loss),
            "train_time_s": t1 - t0,
            "val_time_s": t2 - t1,
        })
 
        torch.save(model.state_dict(), os.path.join(save_dir, f"iter{done}.pth"))
 
    return stats