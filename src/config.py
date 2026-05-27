"""
Configuration file for Forgetful Networks project
All hyperparameters and settings in one place
"""

import torch

class Config:
    """Base configuration"""
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Data
    dataset = 'cifar10'  # Options: cifar10, cifar100, mnist
    data_root = './data'
    num_classes = 10  # 10 for CIFAR-10, 100 for CIFAR-100
    num_workers = 4
    
    # Model
    model_name = 'resnet18'
    pretrained = False
    
    # Training
    batch_size = 128  # Can go up to 256 on T4 with FP16
    num_epochs = 100
    learning_rate = 0.1
    momentum = 0.9
    weight_decay = 5e-4
    
    # Learning rate schedule
    lr_scheduler = 'cosine'  # Options: cosine, step, multistep
    lr_milestones = [60, 120, 160]  # For multistep scheduler
    lr_gamma = 0.2
    
    # Mixed precision training (saves VRAM)
    use_amp = True  # Automatic Mixed Precision
    
    # Optimizer
    optimizer_type = 'sgd'  # Options: sgd, adam, adamw8bit
    use_8bit_adam = True  # Use 8-bit AdamW to save memory
    
    # Checkpointing
    checkpoint_dir = './checkpoints'
    save_freq = 10  # Save every N epochs
    
    # Logging
    log_dir = './logs'
    use_wandb = False  # Set to True to use Weights & Biases
    wandb_project = 'forgetful-networks'
    print_freq = 50  # Print every N iterations
    
    # Memory Map settings (Week 2)
    track_memory_map = False  # Enable in Week 2
    memory_map_dir = './memory_maps'
    top_k_weights = 1000  # Track top-k important weights per sample
    
    # Forgetting settings (Week 3)
    forget_class = None  # Which class to forget (None = no forgetting)
    forget_method = 'weight_zeroing'  # Options: weight_zeroing, gradient_ascent
    
    # Evaluation settings
    eval_freq = 5  # Evaluate every N epochs
    
    # Random seed for reproducibility
    seed = 42


class DebugConfig(Config):
    """Fast configuration for debugging"""
    batch_size = 64
    num_epochs = 2
    num_workers = 2
    print_freq = 10
    save_freq = 1


class FullConfig(Config):
    """Full training configuration for final experiments"""
    batch_size = 256  # Larger batch for T4
    num_epochs = 200
    use_wandb = True


# Easy access
def get_config(mode='default'):
    """Get configuration based on mode"""
    if mode == 'debug':
        return DebugConfig()
    elif mode == 'full':
        return FullConfig()
    else:
        return Config()


if __name__ == '__main__':
    # Test config
    cfg = get_config('default')
    print(f"Device: {cfg.device}")
    print(f"Batch size: {cfg.batch_size}")
    print(f"Using AMP: {cfg.use_amp}")
    print(f"Dataset: {cfg.dataset}")
