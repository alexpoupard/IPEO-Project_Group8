# model training
# based on: ex9_solution.ipynb, ex8_solution.ipynb
# and on: https://github.com/milesial/Pytorch-UNet/blob/master/train.py and https://github.com/Orion-AI-Lab/WildFireSpread/blob/main/train_unet2d.py


#---------------------------------------------------------------------------
# Training configuration
#---------------------------------------------------------------------------

#uncomment wished loss function
LOSS_FUNCTION = "bce"
# LOSS_FUNCTION = "bce_dice"

#uncomment wished model
MODEL = 

LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4

NUM_EPOCHS = 50
BATCH_SIZE = 16

#---------------------------------------------------------------------------
# imports
#---------------------------------------------------------------------------
from torch.nn import CrossEntropyLoss
from tqdm.auto import tqdm
from loss import get_loss
from model import UNet_1
from model import UNet_2

#---------------------------------------------------------------------------
# loss function
#---------------------------------------------------------------------------
criterion = get_loss(LOSS_FUNCTION)

#---------------------------------------------------------------------------
# Training step from ex8_solution.ipynb 
# (without accuracy due to the imbalanced data)
#---------------------------------------------------------------------------

def training_step(batch, model, optimizer, device=device):
    model.train()
    optimizer.zero_grad()

    x, y = batch

    model = model.to(device)
    x = x.to(device)
    y = y.to(device)

    y_hat = model(x)                    # forward pass
    loss = criterion(y_hat, y)          # loss calculation

    loss.backward()                     # backpropagation of gradients
    optimizer.step()                    # update model parameters

    return loss


# Training epoch from ex9_solution.ipynb 
#---------------------------------------------------------------------------
def train_epoch(train_dl, model, optimizer):
    losses = []

    for batch in tqdm(train_dl, desc='training'):
        # call training_step
        loss = training_step(batch, model, optimizer)

        losses.append(loss.cpu().detach().numpy())

    # return averaged losses 
    return np.stack(losses).mean()

#---------------------------------------------------------------------------
# Validation & prediction step from ex9_solution.ipynb 
#---------------------------------------------------------------------------
@torch.no_grad()        # we don't need gradients for validation
def prediction_step(batch, model, device=device):
    # prediction step code from Exercise 8
    model.eval()

    x, y = batch

    model = model.to(device)
    x = x.to(device)
    y = y.to(device)

    y_hat = model(x)
    loss = criterion(y_hat, y)

    predictions = y_hat.argmax(1).cpu().detach().numpy()
    ground_truth = y.cpu().detach().numpy()

    return loss


def validate_epoch(val_dl, model):
    losses, accuracies = [], []

    for batch in tqdm(val_dl, desc='validation'):
        # TODO call prediction_step
        loss, accuracy = prediction_step(batch, model)

        losses.append(loss.cpu().detach().numpy())
        accuracies.append(accuracy)

    # return averaged losses and accuracies
    return np.stack(losses).mean(), np.stack(accuracies).mean()

'''
    @torch.no_grad()
def prediction_step(batch, model, criterion, device, amp=False):
    model.eval()
    x, y = batch[0].to(device), batch[1].to(device)
    _sync(device); t0 = time.perf_counter()
    with torch.autocast(device_type=device.type, enabled=amp):
        logits = model(x)
    _sync(device); dt = time.perf_counter() - t0
    logits = logits.float()
    return criterion(logits, y), logits.softmax(1)[:, 1], y, dt
 
 
def validate(val_dl, model, criterion, device, amp=False, thr=0.5):
    """Loss, fire metrics over the WHOLE split, and inference time (ms per sample)."""
    metrics, total, n_batches, n_samples, t_inf = FireMetrics(device), 0.0, 0, 0, 0.0
    for batch in tqdm(val_dl, desc="validation", leave=False):
        loss, p_fire, y, dt = prediction_step(batch, model, criterion, device, amp)
        metrics.update(p_fire, y)
        total += loss.item(); n_batches += 1; n_samples += y.shape[0]; t_inf += dt
    out = metrics.compute(thr)
    out["loss"] = total / max(n_batches, 1)
    out["infer_ms_per_sample"] = 1000 * t_inf / max(n_samples, 1)
    return out
'''

#---------------------------------------------------------------------------
# Optimizer
#---------------------------------------------------------------------------

model = Hypercolumn()
optimizer = SGD(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

batch = next(iter(train_dl))
loss, accuracy = training_step(batch, model, optimizer)
print(f"loss {loss.item():.2f}, accuracy {accuracy*100:.2f}%")


#---------------------------------------------------------------------------
# Training function
#---------------------------------------------------------------------------


def train(MODEL

# start from a fresh model
model = Hypercolumn().to(device)
optimizer = SGD(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
torch.save(model.state_dict(), 'checkpoints_hypercolumn/epoch0.pth')

stats = []
for epoch in range(1, NUM_EPOCHS + 1):
    train_loss, train_accuracy = train_epoch(train_dl, model, optimizer)
    val_loss, val_accuracy = validate_epoch(val_dl, model)

    print(f"epoch {epoch}: train loss {train_loss:.2f}, accuracy {train_accuracy*100:.2f}% | "
          f"val loss {val_loss:.2f}, accuracy {val_accuracy*100:.2f}%")
    stats.append({
        "epoch": epoch,
        "trainloss": float(train_loss), "trainaccuracy": float(train_accuracy),
        "valloss": float(val_loss), "valaccuracy": float(val_accuracy)
    })

    torch.save(model.state_dict(), f'checkpoints_hypercolumn/epoch{epoch}.pth')


