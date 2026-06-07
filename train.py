import sys
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR / 'src'))

import numpy as np
import torch
from torch.utils.data import DataLoader
import json
from datetime import datetime

from dataset import BraTSDataset
from transforms import get_train_transforms, get_val_transforms
from model import UNet3D
from losses import BCEDiceLoss, ChannelwiseDiceLoss

# Training configuration
CONFIG = {
    'data_dir':        str(BASE_DIR / 'data' / 'brats2023'),
    'checkpoint_dir':  str(BASE_DIR / 'checkpoints'),
    'results_dir':     str(BASE_DIR / 'results'),

    # Data
    'patch_size' : (128, 128, 128),
    'tumor_sample_rate': 0.8,
    'train_val_split': 0.8,
    'seed': 42,

    # Training
    'num_epochs': 50,
    'batch_size': 1,
    'learning_rate': 1e-4,
    'weight_decay': 1e-5,
    'num_workers': 0,

    # Model
    'in_channels': 4,
    'out_channels': 3,
    'base_channels': 32,

    # Early stopping
    'patience': 10,
}

def get_patients(data_dir, seed, train_val_split):
    """
    Load patient IDs from the data directory and split into train/val sets.
    """
    data_dir = Path(data_dir)
    patients = sorted([p for p in data_dir.iterdir() if p.is_dir()])
    
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)

    split = int(len(patients) * train_val_split)
    train_dirs = patients[:split]
    val_dirs = patients[split:]

    print(f"Total patients: {len(patients)}")
    print(f"Train patients: {len(train_dirs)}")
    print(f"Validation patients: {len(val_dirs)}")
    return train_dirs, val_dirs


def train_one_epoch(model, data_loader, optimizer, criterion, device):
    """
    Run one epoch of training.
    Returns average training loss for the epoch.
    """
    model.train()
    total_loss = 0.0
    
    for batch_idx, (images, masks) in enumerate(data_loader):
        images = images.to(device)
        masks = masks.to(device)

        # Forward pass, loss calculation, backward pass, and optimization step
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Gradient clipping
        optimizer.step()

        total_loss += loss.item()

        if (batch_idx + 1) % 10 == 0:
            print(f"Batch {batch_idx + 1}/{len(data_loader)}, Loss: {loss.item():.4f}")

    return total_loss / len(data_loader)


def validate(model, data_loader, criterion, channelwise, device):
    """
    Run validation and return average loss and per-channel Dice scores.
    """
    model.eval()
    total_loss = 0.0
    all_dice_scores = {'whole_tumor': [], 'tumor_core': [], 'enhancing': []}

    with torch.no_grad():
        for images, masks in data_loader:
            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)
            loss = criterion(logits, masks)
            total_loss += loss.item()

            # Get per-channel Dice scores
            dice_scores = channelwise(logits, masks)
            all_dice_scores['whole_tumor'].append(dice_scores['whole_tumor'])
            all_dice_scores['tumor_core'].append(dice_scores['tumor_core'])
            all_dice_scores['enhancing'].append(dice_scores['enhancing'])

    mean_dice_scores = {k: np.mean(v) for k, v in all_dice_scores.items()}
    mean_dice_scores['mean_dice'] = np.mean(list(mean_dice_scores.values()))
    
    return total_loss / len(data_loader), mean_dice_scores

def save_checkpoint(model, optimizer, epoch, val_dice, path):
    """
    Save model checkpoint.
    """
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_dice': val_dice
    }, path)

def train():
    torch.manual_seed(CONFIG['seed'])
    np.random.seed(CONFIG['seed'])

    # Set up device
    os.makedirs(CONFIG['checkpoint_dir'], exist_ok=True)
    os.makedirs(CONFIG['results_dir'], exist_ok=True)

    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f"Training on: {device}")

    # Data preparation
    train_dirs, val_dirs = get_patients(
        CONFIG['data_dir'], 
        CONFIG['seed'], 
        CONFIG['train_val_split']
    )

    train_dataset = BraTSDataset(
        patient_dirs=train_dirs,
        patch_size=CONFIG['patch_size'],
        tumor_sample_rate=CONFIG['tumor_sample_rate'],
        transform=get_train_transforms()
    )
    
    val_dataset = BraTSDataset(
        patient_dirs=val_dirs,
        patch_size=CONFIG['patch_size'],
        transform=get_val_transforms(),
        mode='val',
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        num_workers=CONFIG['num_workers'],
        pin_memory=False   
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=CONFIG['num_workers'],
    )

    # Model
    model = UNet3D(
        in_channels=CONFIG['in_channels'],
        out_channels=CONFIG['out_channels'],
        base_channels=CONFIG['base_channels']   
    ).to(device)

    # Optimzer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG['learning_rate'],
        weight_decay=CONFIG['weight_decay']
    )

    # Scheduler 
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=CONFIG['num_epochs'],
        eta_min=1e-6, 
    )

    # Loss function
    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
    channelwise = ChannelwiseDiceLoss()

    # Training loop
    best_val_dice = 0.0
    epochs_no_improve = 0
    history = []

    print(f"Starting training for {CONFIG['num_epochs']} epochs...")
    print(f"{'Epoch':>6} | {'Train Loss':>12} | {'Val Loss':>10}" 
        f" | {'WT Dice':>9} | {'TC Dice':>9} | {'ET Dice':>9} | {'LR':>10}")
    print("-" * 80)

    for epoch in range(1, CONFIG['num_epochs'] + 1):
        # Train for one epoch
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        
        # Validate
        val_loss, val_dice = validate(
            model, val_loader, criterion, channelwise,  device
        )

        # Scheduler step
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # Logging
        print(f"{epoch:>6} | {train_loss:>12.4f} | {val_loss:>10.4f} | "
              f"{val_dice['whole_tumor']:>9.4f} | {val_dice['tumor_core']:>9.4f} | "
              f"{val_dice['enhancing']:>9.4f} | {current_lr:>10.2e}") 
        
        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            **val_dice,
            'lr': current_lr,
        })

        # Save the best model
        if val_dice['mean_dice'] > best_val_dice:
            best_val_dice = val_dice['mean_dice']
            epochs_no_improve = 0
            save_checkpoint(
                model, optimizer, epoch, val_dice['mean_dice'], 
                os.path.join(CONFIG['checkpoint_dir'], 'best_model.pth')
            )
        else:
            epochs_no_improve += 1

        # Early stopping
        if epochs_no_improve >= CONFIG['patience']:
            print(f"Early stopping triggered after {epoch} epochs."
                  f" No improvement in validation Dice for {CONFIG['patience']} consecutive epochs.")
            break

    # Save training history
    history_path = os.path.join(CONFIG['results_dir'], f'training_history_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=4)
    print(f"Training complete. Best mean Dice: {best_val_dice:.4f}")
    print(f"Training history saved to: {history_path}")

if __name__ == "__main__":
    train()