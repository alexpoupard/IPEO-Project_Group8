# Loss functions for binary (fire / no fire) segmentation
#
# based on: Anastasiou, Nikolaos, Spyros Kondylatos, and Ioannis Papoutsis. 2026. “Wildfire Spread Forecasting with Deep Learning.” IEEE Access 14: 51361-51373. IEEE. https://github.com/Orion-AI-Lab/WildFireSpread/tree/main
# Inputs: logits (B, 1, H, W) raw model output (no sigmoid)
#         y      (B, H, W)    0 = no fire, 1 = fire, -1 = ignore (ocean / excluded pixels)

#--------------------------------------------------------------------------------------
# Imports
#--------------------------------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F


#--------------------------------------------------------------------------------------
# ...
#--------------------------------------------------------------------------------------
 
IGNORE_INDEX = -1
 
 
def _valid_pixels(logits, y):
    """Flatten to the valid (y != -1) pixels: returns 1D logits and 1D float targets."""
    logits = logits.squeeze(1)                    # (B, 1, H, W) -> (B, H, W)
    valid = y != IGNORE_INDEX
    return logits[valid], y[valid].float()

#--------------------------------------------------------------------------------------------
# loss functions from https://github.com/Orion-AI-Lab/WildFireSpread/blob/main/unet/loss.py
#--------------------------------------------------------------------------------------------

class BCELoss(nn.Module):
    def __init__(self, pos_weight=None):
        """pos_weight: e.g. 10.0 to weight fire pixels 10x (fire is rare)."""
        super().__init__()
        self.register_buffer("pos_weight", None if pos_weight is None else torch.tensor([float(pos_weight)]))
 
    def forward(self, logits, y):
        p, t = _valid_pixels(logits, y)
        if t.numel() == 0:                        # patch without any valid pixel (e.g. only ocean)
            return logits.sum() * 0.0
        return F.binary_cross_entropy_with_logits(p, t, pos_weight=self.pos_weight)
        
 
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth
 
    def forward(self, logits, y):
        p, t = _valid_pixels(logits, y)
        if t.numel() == 0:
            return logits.sum() * 0.0
        p = torch.sigmoid(p)
        intersection = (p * t).sum()
        return 1 - (2.0 * intersection + self.smooth) / (p.sum() + t.sum() + self.smooth)


class BCEDiceLoss(nn.Module):
    def __init__(self, smooth=1e-6, bce_weight=0.5, dice_weight=0.5, pos_weight=None):
        super(BCEDiceLoss, self).__init__()
        self.bce = BCELoss(pos_weight)
        self.dice = DiceLoss(smooth=smooth)
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, preds, targets):
        bce_loss = self.bce(preds, targets)
        dice_loss = self.dice(preds, targets)
        return (self.bce_weight * bce_loss) + (self.dice_weight * dice_loss)

#---------------------------------------------------------------------------------------------
# get loss - two possible loss functions - allows to switch between them
#----------------------------------------------------------------------------------------------

def get_loss(loss_name, pos_weight=None):
    loss_name = loss_name.lower()
    if loss_name == "bce":
        return BCELoss(pos_weight)
    elif loss_name == "bce_dice":
        return BCEDiceLoss(pos_weight=pos_weight)
    else:
        raise ValueError(f"Unknown loss function: {loss_name}")