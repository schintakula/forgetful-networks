"""
Train baseline ResNet-18 on CIFAR-10
This is our starting point - a standard training pipeline
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
import time
import os
from pathlib import Path

# Add parent directory to path
import sys
sys.path.append(str(Path(__file__).parent))

from config import get_config
from models.resnet import ResNet18, count_parameters
from data.datasets import get_cifar10_loaders


def train_epoch(model, train_loader, criterion, optimizer, scaler, 
                device, epoch, cfg):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    start_time = time.time()
    
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)
        
        # Forward pass with mixed precision
        if cfg.use_amp:
            with autocast():
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            
            # Backward pass
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            # Standard training
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        # Print progress
        if (batch_idx + 1) % cfg.print_freq == 0:
            print(f'Epoch: {epoch} | Batch: {batch_idx+1}/{len(train_loader)} | '
                  f'Loss: {total_loss/(batch_idx+1):.3f} | '
                  f'Acc: {100.*correct/total:.2f}% '
                  f'({correct}/{total})')
    
    epoch_time = time.time() - start_time
    avg_loss = total_loss / len(train_loader)
    accuracy = 100. * correct / total
    
    print(f'\nTrain Epoch {epoch}: Loss: {avg_loss:.3f} | '
          f'Acc: {accuracy:.2f}% | Time: {epoch_time:.1f}s')
    
    return avg_loss, accuracy


def test(model, test_loader, criterion, device):
    """Evaluate model on test set"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    avg_loss = total_loss / len(test_loader)
    accuracy = 100. * correct / total
    
    print(f'Test: Loss: {avg_loss:.3f} | Acc: {accuracy:.2f}%')
    
    return avg_loss, accuracy


def save_checkpoint(model, optimizer, epoch, accuracy, cfg, filename):
    """Save model checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'accuracy': accuracy,
        'config': cfg
    }
    
    save_path = Path(cfg.checkpoint_dir) / filename
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, save_path)
    print(f'Checkpoint saved: {save_path}')


def main():
    # Get configuration
    cfg = get_config('default')  # Change to 'debug' for faster testing
    print(f"Configuration: {cfg.__class__.__name__}")
    print(f"Device: {cfg.device}")
    print(f"Using AMP: {cfg.use_amp}")
    
    # Set random seed
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(cfg.seed)
    
    # Create data loaders
    print("\nLoading CIFAR-10...")
    train_loader, test_loader = get_cifar10_loaders(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        data_root=cfg.data_root
    )
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Create model
    print("\nCreating ResNet-18...")
    model = ResNet18(num_classes=cfg.num_classes).to(cfg.device)
    print(f"Parameters: {count_parameters(model):,}")
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer
    if cfg.optimizer_type == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=cfg.learning_rate,
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay
        )
    elif cfg.optimizer_type == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay
        )
    else:
        raise ValueError(f"Unknown optimizer: {cfg.optimizer_type}")
    
    # Learning rate scheduler
    if cfg.lr_scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.num_epochs
        )
    elif cfg.lr_scheduler == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=30, gamma=cfg.lr_gamma
        )
    elif cfg.lr_scheduler == 'multistep':
        scheduler = optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=cfg.lr_milestones, gamma=cfg.lr_gamma
        )
    else:
        scheduler = None
    
    # Mixed precision scaler
    scaler = GradScaler() if cfg.use_amp else None
    
    # Training loop
    print("\n" + "="*60)
    print("Starting training...")
    print("="*60)
    
    best_accuracy = 0.0
    
    for epoch in range(1, cfg.num_epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{cfg.num_epochs}")
        print(f"Learning rate: {optimizer.param_groups[0]['lr']:.6f}")
        print(f"{'='*60}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, scaler,
            cfg.device, epoch, cfg
        )
        
        # Test
        if epoch % cfg.eval_freq == 0:
            test_loss, test_acc = test(model, test_loader, criterion, cfg.device)
            
            # Save best model
            if test_acc > best_accuracy:
                best_accuracy = test_acc
                save_checkpoint(model, optimizer, epoch, test_acc, cfg, 
                              'best_model.pth')
        
        # Update learning rate
        if scheduler is not None:
            scheduler.step()
        
        # Save checkpoint periodically
        if epoch % cfg.save_freq == 0:
            save_checkpoint(model, optimizer, epoch, test_acc, cfg,
                          f'checkpoint_epoch_{epoch}.pth')
    
    print("\n" + "="*60)
    print("Training completed!")
    print(f"Best test accuracy: {best_accuracy:.2f}%")
    print("="*60)
    
    # Final save
    save_checkpoint(model, optimizer, cfg.num_epochs, test_acc, cfg,
                   'final_model.pth')


if __name__ == '__main__':
    main()
