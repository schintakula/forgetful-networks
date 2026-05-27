# Quick Start Guide - Forgetful Networks

## Step 1: Setup (5 minutes)

### Download and Extract
1. Download the `forgetful_networks` folder
2. Extract to your working directory
3. Open terminal/command prompt in this directory

### Install Dependencies
```bash
# Install required packages
pip install -r requirements.txt

# If you get errors, install individually:
pip install torch torchvision numpy matplotlib scikit-learn
```

### Verify Setup
```bash
# Run the setup checker
python check_setup.py
```

**Expected output:**
```
✅ All checks passed (7/7)
You're ready to start training!
```

## Step 2: Train Your First Model (10 minutes)

### Quick Test (2 epochs, ~2 minutes)
```bash
python train_baseline.py
```

This will:
- Download CIFAR-10 dataset (~170 MB) automatically
- Train ResNet-18 for 100 epochs
- Save checkpoints to `./checkpoints/`
- Print progress every 50 batches

**Expected output:**
```
Configuration: Config
Device: cuda
Using AMP: True

Loading CIFAR-10...
Train samples: 50000
Test samples: 10000

Creating ResNet-18...
Parameters: 11,173,962

Starting training...
Epoch: 1 | Batch: 50/391 | Loss: 2.123 | Acc: 21.43%
...
```

### Monitor Training
Watch for:
- **Loss decreasing**: Should go from ~2.3 → ~0.5
- **Accuracy increasing**: Should reach ~90%+ after 100 epochs
- **Time per epoch**: ~30-40 seconds on T4 GPU

## Step 3: Check Results

### View Saved Models
```bash
ls checkpoints/
# Should see: best_model.pth, checkpoint_epoch_10.pth, etc.
```

### Load and Test
```python
import torch
from models.resnet import ResNet18

# Load best model
model = ResNet18(num_classes=10)
checkpoint = torch.load('checkpoints/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
print(f"Best accuracy: {checkpoint['accuracy']:.2f}%")
```

## Common Issues & Solutions

### Issue 1: "CUDA out of memory"
**Solution:** Reduce batch size in `config.py`
```python
batch_size = 64  # Default is 128
```

### Issue 2: "No module named 'models'"
**Solution:** Run from project root directory
```bash
cd forgetful_networks  # Make sure you're here
python train_baseline.py
```

### Issue 3: Slow training on CPU
**Solution:** Use Colab if no GPU
1. Upload folder to Google Drive
2. Open Colab notebook
3. Mount Drive and run from there

### Issue 4: Download fails
**Solution:** Pre-download CIFAR-10
```python
import torchvision
torchvision.datasets.CIFAR10(root='./data', train=True, download=True)
```

## What's Next?

Once baseline training works, we'll add:
1. **Week 2**: Memory map tracking during training
2. **Week 3**: Forgetting mechanisms  
3. **Week 4**: Evaluation framework
4. **Week 5**: Architecture modifications
5. **Week 6**: Complete integration

## Quick Reference

### File Structure
```
forgetful_networks/
├── train_baseline.py      ← Start here
├── check_setup.py         ← Verify setup
├── config.py              ← Change settings here
├── models/
│   └── resnet.py          ← Model definition
└── data/
    └── datasets.py        ← Data loading
```

### Key Configuration Options (config.py)
```python
batch_size = 128           # Lower if OOM
num_epochs = 100           # Reduce for faster testing
use_amp = True             # Mixed precision (saves memory)
num_workers = 4            # Reduce if CPU limited
print_freq = 50            # Print every N batches
```

### Testing Different Modes
```python
# Fast debug mode (2 epochs)
cfg = get_config('debug')

# Full training (200 epochs)
cfg = get_config('full')

# Default (100 epochs)
cfg = get_config('default')
```

## Success Criteria

After training completes, you should have:
- ✅ Model trained to >85% accuracy on CIFAR-10
- ✅ Checkpoints saved in `./checkpoints/`
- ✅ Training completed without errors
- ✅ GPU memory usage ~1.5-2GB (check with `nvidia-smi`)

## Need Help?

If you encounter issues:
1. Check `check_setup.py` output
2. Try debug mode first: `cfg = get_config('debug')`
3. Reduce batch size if memory errors
4. Use CPU if no GPU (will be slower)

## Ready for Week 2?

Once this works, we'll implement:
- Memory map tracking during training
- Fisher Information computation
- Sample-to-weight mapping
- Provenance record structure

Let me know when baseline training works and you're ready to proceed!
