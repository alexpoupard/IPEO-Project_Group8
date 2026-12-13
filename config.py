# Builds everything that depends on an experiment config: model, loss and optimizer.
#
# keep the Notebook as clean as possible
#
# Usage in the notebook:
#   config1 = dict(BASE, name="unet1_bce_sgd")                       # BASE with changes
#   config2 = dict(BASE, name="unet2_bce_adam", model="unet2")
#   model, criterion, optimizer = build(config1, N_CHANNELS, device)

from torch.optim import Adam, SGD
from model import UNet_1, UNet_2
from loss import get_loss

# default settings: a config only needs to list what differs from these
BASE = dict(
    name="run",                 # used for the checkpoint / result file names
    model="unet1",              # "unet1" or "unet2"
    depth=2,                    # number of 2x downsamplings (20 -> 10 -> 5 for depth 2)
    dropout=0.3,                # only used by unet2
    loss="bce",                 # "bce" or "bce_dice"
    pos_weight=None,            # e.g. 10.0 to weight fire pixels more (fire is rare)
    optimizer="adam",           # "adam" optional use "sgd" (adam is also used in https://github.com/Orion-AI-Lab/WildFireSpread/blob/main/train_unet2d.py) adam is a adaptive optimizer
    lr=1e-3,
    weight_decay=1e-4,
    iters= 600,
    eval_every= 200,            # increase - but avoid overfitt & look out for optimum of computational costs and result
    
)


def build(config, n_channels, device):
    """Return (model, criterion, optimizer) for a config dict."""
    unknown = set(config) - set(BASE)
    if unknown:                                           # catches typos like "lr_" or "epoch"
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")

    # model
    if config["model"] == "unet1":
        model = UNet_1(n_channels, depth=config["depth"])
    elif config["model"] == "unet2":
        widths = tuple(32 * 2 ** i for i in range(config["depth"]))      # depth 2 -> (32, 64)
        model = UNet_2(n_channels, num_filters=widths, dropout_rate=config["dropout"])
    else:
        raise ValueError(f"Unknown model: {config['model']}")
    model = model.to(device)

    # loss
    criterion = get_loss(config["loss"], config["pos_weight"]).to(device)

    # optimizer (needs the model's parameters, so it is created after the model)
    if config["optimizer"] == "adam":
        optimizer = Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    elif config["optimizer"] == "sgd":
        optimizer = SGD(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"], momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer: {config['optimizer']}")

    return model, criterion, optimizer
