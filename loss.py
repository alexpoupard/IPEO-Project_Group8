# extra loss fuciton

# based on: https://github.com/Orion-AI-Lab/WildFireSpread/blob/main/train_unet2d.py


#----------------------------------------------------------------------------------------------
# loss functions from https://github.com/Orion-AI-Lab/WildFireSpread/blob/main/train_unet2d.py
#----------------------------------------------------------------------------------------------
        
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6, reduction='mean'):
        """
        Dice Loss for binary segmentation tasks.
        
        Parameters:
        - smooth: Smoothing factor to avoid division by zero (default is 1e-6).
        - reduction: 'mean' or 'sum' to apply reduction over batch.
        """
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.reduction = reduction

    def forward(self, preds, targets):
        """
        Parameters:
        - preds: Predictions (logits before sigmoid), shape: (batch_size, 1, height, width, ...)
        - targets: Ground truth labels (binary 0 or 1), shape: (batch_size, 1, height, width, ...)
        """
        # Apply sigmoid to convert logits to probabilities
        preds = torch.sigmoid(preds)

        # Flatten the tensors to compute dice over the entire volume
        preds = preds.view(-1)
        targets = targets.view(-1)

        # Calculate intersection and union
        intersection = (preds * targets).sum()
        total = preds.sum() + targets.sum()

        # Compute Dice score and Dice loss
        dice_score = (2.0 * intersection + self.smooth) / (total + self.smooth)
        dice_loss = 1 - dice_score

        # Apply reduction ('mean' or 'sum')
        if self.reduction == 'mean':
            return dice_loss.mean()
        elif self.reduction == 'sum':
            return dice_loss.sum()
        else:
            return dice_loss


class BCEDiceLoss(nn.Module):
    def __init__(self, smooth=1e-6, bce_weight=0.5, dice_weight=0.5):
        super(BCEDiceLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(smooth=smooth)
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, preds, targets):
        bce_loss = self.bce(preds, targets)
        dice_loss = self.dice(preds, targets)
        return (self.bce_weight * bce_loss) + (self.dice_weight * dice_loss)

#---------------------------------------------------------------------------------------------
# get loss - two possible loss functions - switch between them
#----------------------------------------------------------------------------------------------

def get_loss(loss_name):
    loss_name = loss_name.lower()
    if loss_name == "bce":
        return nn.BCEWithLogitsLoss()
    elif loss_name == "bce_dice":
        return BCEDiceLoss()
    else:
        raise ValueError(f"Unknown loss function: {loss_name}")