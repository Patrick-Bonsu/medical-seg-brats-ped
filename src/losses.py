import torch
import torch.nn as nn

class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        """
        logits / inputs: (B, C, D, H, W) - predicted probabilities
        targets: (B, C, D, H, W) - ground truth
        """
        probs = torch.sigmoid(logits)
        
        probs = probs.view(probs.shape[0], probs.shape[1], -1)  # Flatten to (B, C, D*H*W)
        targets = targets.view(targets.shape[0], targets.shape[1], -1)  # Flatten to (B, C, D*H*W)

        # Dice coefficient calculation
        intersection = (probs * targets).sum(dim=2)
        union = probs.sum(dim=2) + targets.sum(dim=2)

        dice_per_channel = (2.0 * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1.0 - dice_per_channel.mean()  # Average over channels
        return dice_loss
    
class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_loss = DiceLoss(
            smooth=1.0
            )
    
    def forward(self, logits, targets):
        bce_loss = self.bce_loss(logits, targets)
        dice_loss = self.dice_loss(logits, targets)

        return self.bce_weight * bce_loss + \
              self.dice_weight * dice_loss

class ChannelwiseDiceLoss(nn.Module):
    """
    Dice loss computed separately per channel, returned as a dict.

    WHY this exists separately:
    During training we use BCEDiceLoss (a single scalar for backprop).
    During evaluation we want to know: is WT good but ET terrible?
    This class gives us that per-class breakdown without affecting
    the training loop.

    This is how BraTS is officially evaluated — three separate
    Dice scores, one per region, not a single average.
    """
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs   = torch.sigmoid(logits)
        probs   = probs.view(probs.shape[0], probs.shape[1], -1)
        targets = targets.view(targets.shape[0], targets.shape[1], -1)

        intersection = (probs * targets).sum(dim=2)
        union        = probs.sum(dim=2) + targets.sum(dim=2)

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)

        # Average over batch, keep channels separate
        # WHY .mean(0): mean over batch dimension (dim 0),
        # keep channel dimension (dim 1) intact
        dice = dice.mean(0)

        return {
            'whole_tumor': dice[0].item(),
            'tumor_core':  dice[1].item(),
            'enhancing':   dice[2].item(),
            'mean':        dice.mean().item(),
        }