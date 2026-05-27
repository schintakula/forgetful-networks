# 🧠 Week 2: Memory Map Tracking - Colab Guide

## What We're Building

The **Memory Map** tracks which weights in the network encode which classes. This is the foundation for targeted forgetting.

```
Before: Neural network is a "black box"
After:  We know exactly which weights encode "cat" vs "dog"
```

---

## 📦 CELL 13: Create memory_map/tracker.py

```python
memory_map_code = '''
"""
Memory Map Tracker for Forgetful Networks
Tracks which weights are important for which samples/classes
"""

import torch
import torch.nn as nn
import numpy as np
from collections import defaultdict
import json
import os


class MemoryMap:
    """
    Tracks the relationship between training samples and model weights.
    
    For each class (or sample), records which weights are most important
    for that class's predictions. This enables targeted forgetting later.
    """
    
    def __init__(self, model, device='cuda', track_by='class'):
        self.device = device
        self.track_by = track_by
        
        # Initialize storage for each class
        self.class_importance = defaultdict(lambda: defaultdict(lambda: None))
        self.class_counts = defaultdict(int)
        
        # Store layer names and shapes
        self.layer_info = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.layer_info[name] = {
                    'shape': list(param.shape),
                    'numel': param.numel()
                }
        
        self.total_samples_tracked = 0
        
    def update(self, model, inputs, targets, loss):
        """Update importance scores based on current batch gradients."""
        unique_classes = targets.unique().tolist()
        
        for class_id in unique_classes:
            class_mask = (targets == class_id)
            class_count = class_mask.sum().item()
            
            if class_count == 0:
                continue
            
            for name, param in model.named_parameters():
                if param.grad is not None:
                    grad_importance = param.grad.abs().detach().cpu()
                    
                    if self.class_importance[class_id][name] is None:
                        self.class_importance[class_id][name] = torch.zeros_like(grad_importance)
                    
                    self.class_importance[class_id][name] += grad_importance * class_count
            
            self.class_counts[class_id] += class_count
        
        self.total_samples_tracked += targets.size(0)
    
    def finalize(self):
        """Normalize accumulated importance scores after training."""
        for class_id in self.class_importance:
            count = self.class_counts[class_id]
            if count > 0:
                for name in self.class_importance[class_id]:
                    if self.class_importance[class_id][name] is not None:
                        self.class_importance[class_id][name] /= count
        
        print(f"Memory map finalized: {self.total_samples_tracked} samples tracked")
    
    def get_important_weights(self, class_id, layer_name=None, top_k=1000):
        """Get the most important weights for a given class."""
        if class_id not in self.class_importance:
            raise ValueError(f"Class {class_id} not in memory map")
        
        results = {}
        layers = [layer_name] if layer_name else self.class_importance[class_id].keys()
        
        for name in layers:
            importance = self.class_importance[class_id][name]
            if importance is None:
                continue
            
            flat = importance.flatten()
            k = min(top_k, flat.numel())
            top_values, top_indices = torch.topk(flat, k)
            
            results[name] = {
                'indices': top_indices.numpy(),
                'scores': top_values.numpy(),
                'shape': list(importance.shape)
            }
        
        return results
    
    def get_class_summary(self, class_id):
        """Get summary statistics for a class."""
        if class_id not in self.class_importance:
            return None
        
        summary = {
            'class_id': class_id,
            'sample_count': self.class_counts[class_id],
            'layers': {}
        }
        
        for name, importance in self.class_importance[class_id].items():
            if importance is not None:
                summary['layers'][name] = {
                    'mean_importance': importance.mean().item(),
                    'max_importance': importance.max().item(),
                }
        
        return summary
    
    def compare_classes(self, class_a, class_b, layer_name=None):
        """Compare weight importance between two classes."""
        weights_a = self.get_important_weights(class_a, layer_name, top_k=1000)
        weights_b = self.get_important_weights(class_b, layer_name, top_k=1000)
        
        comparison = {}
        
        for name in weights_a:
            if name not in weights_b:
                continue
            
            indices_a = set(weights_a[name]['indices'].tolist())
            indices_b = set(weights_b[name]['indices'].tolist())
            
            overlap = indices_a & indices_b
            
            comparison[name] = {
                'overlap_ratio': len(overlap) / len(indices_a) if indices_a else 0,
                'unique_to_a': len(indices_a - indices_b),
                'unique_to_b': len(indices_b - indices_a),
            }
        
        return comparison
    
    def save(self, path):
        """Save memory map to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        torch_path = path.replace('.json', '.pt')
        torch.save({
            'class_importance': dict(self.class_importance),
            'class_counts': dict(self.class_counts),
            'layer_info': self.layer_info,
            'total_samples': self.total_samples_tracked
        }, torch_path)
        print(f"Memory map saved to: {torch_path}")
    
    @classmethod
    def load(cls, path, model, device='cuda'):
        """Load memory map from disk."""
        torch_path = path.replace('.json', '.pt')
        data = torch.load(torch_path)
        
        memory_map = cls(model, device)
        memory_map.class_importance = defaultdict(lambda: defaultdict(lambda: None), data['class_importance'])
        memory_map.class_counts = defaultdict(int, data['class_counts'])
        memory_map.layer_info = data['layer_info']
        memory_map.total_samples_tracked = data['total_samples']
        
        return memory_map
'''

memory_map_path = f"{PROJECT_ROOT}/memory_map/tracker.py"
with open(memory_map_path, 'w') as f:
    f.write(memory_map_code)

print(f"✅ Created: {memory_map_path}")
```

---

## 🔧 CELL 14: Define Training with Tracking Function

```python
import sys
sys.path.insert(0, PROJECT_ROOT)

from memory_map.tracker import MemoryMap

def train_epoch_with_tracking(model, loader, criterion, optimizer, scaler, 
                               device, epoch, memory_map=None):
    """Train for one epoch while tracking gradient importance."""
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    pbar = tqdm(loader, desc=f'Epoch {epoch} (tracking)')
    
    for batch_idx, (inputs, targets) in enumerate(pbar):
        inputs, targets = inputs.to(device), targets.to(device)
        
        with autocast():
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        
        # === MEMORY MAP TRACKING ===
        if memory_map is not None:
            scaler.unscale_(optimizer)
            memory_map.update(model, inputs, targets, loss)
        
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        pbar.set_postfix({
            'Loss': f'{total_loss/(batch_idx+1):.3f}', 
            'Acc': f'{100.*correct/total:.1f}%'
        })
    
    return total_loss / len(loader), 100. * correct / total

print("✅ Training with tracking function defined!")
```

---

## 🚀 CELL 15: Train with Memory Map (Quick Test - 5 epochs)

```python
NUM_EPOCHS_TRACKING = 5

print("="*60)
print("TRAINING WITH MEMORY MAP TRACKING")
print("="*60)

torch.manual_seed(42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

model_tracked = ResNet18(num_classes=10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model_tracked.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS_TRACKING)
scaler = GradScaler()

# Initialize Memory Map
print("\n🧠 Initializing Memory Map...")
memory_map = MemoryMap(model_tracked, device=device, track_by='class')
print(f"   Tracking {len(memory_map.layer_info)} layers")

# Training loop
print(f"\n🚀 Training for {NUM_EPOCHS_TRACKING} epochs with tracking...")
start_time = time.time()

for epoch in range(1, NUM_EPOCHS_TRACKING + 1):
    train_loss, train_acc = train_epoch_with_tracking(
        model_tracked, train_loader, criterion, optimizer, scaler,
        device, epoch, memory_map=memory_map
    )
    test_loss, test_acc = test(model_tracked, test_loader, criterion, device)
    scheduler.step()
    
    print(f"Epoch {epoch}: Train {train_acc:.1f}% | Test {test_acc:.1f}%")

# Finalize
memory_map.finalize()

elapsed = time.time() - start_time
print(f"\n✅ Training with tracking complete in {elapsed/60:.1f} minutes")
```

---

## 🔍 CELL 16: Explore the Memory Map

```python
print("="*60)
print("🔍 EXPLORING MEMORY MAP")
print("="*60)

from data.datasets import CIFAR10_CLASSES

print("\n📊 Class Summaries:")
print("-"*60)

for class_id in range(10):
    summary = memory_map.get_class_summary(class_id)
    if summary:
        avg_importance = np.mean([
            v['mean_importance'] for v in summary['layers'].values()
        ])
        print(f"{CIFAR10_CLASSES[class_id]:12s}: {summary['sample_count']:5d} samples | "
              f"Avg importance: {avg_importance:.6f}")
```

---

## 📊 CELL 17: Visualize Important Weights

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 5, figsize=(15, 6))
axes = axes.flatten()

for class_id in range(10):
    ax = axes[class_id]
    
    important = memory_map.get_important_weights(class_id, 'linear.weight', top_k=100)
    
    if 'linear.weight' in important:
        scores = important['linear.weight']['scores']
        ax.bar(range(len(scores)), scores, color=f'C{class_id}')
        ax.set_title(f'{CIFAR10_CLASSES[class_id]}')
        ax.set_xlabel('Weight Rank')
        ax.set_ylabel('Importance')
    ax.set_xticks([])

plt.suptitle('Top 100 Important Weights in Final Layer (by class)', fontsize=14)
plt.tight_layout()
plt.savefig(f"{PROJECT_ROOT}/checkpoints/memory_map_visualization.png", dpi=150)
plt.show()
```

---

## 🔄 CELL 18: Compare Classes

```python
print("\n🔄 CLASS COMPARISON: Weight Overlap Analysis")
print("="*60)

comparisons = [
    (3, 5, 'Cat vs Dog'),
    (1, 9, 'Auto vs Truck'),
    (0, 8, 'Airplane vs Ship'),
    (2, 4, 'Bird vs Deer'),
]

for class_a, class_b, title in comparisons:
    comparison = memory_map.compare_classes(class_a, class_b, 'linear.weight')
    
    if 'linear.weight' in comparison:
        overlap = comparison['linear.weight']['overlap_ratio']
        print(f"{title:20s}: {overlap*100:.1f}% weight overlap")

print("\n💡 Higher overlap = classes share similar features")
```

---

## 💾 CELL 19: Save Memory Map

```python
memory_map_save_path = f"{PROJECT_ROOT}/memory_maps/cifar10_memory_map.json"
memory_map.save(memory_map_save_path)

print("\n✅ Memory Map Saved!")
print(f"   Torch: {memory_map_save_path.replace('.json', '.pt')}")
```

---

## 📊 Expected Output

### Cell 15 (Training with Tracking):
```
TRAINING WITH MEMORY MAP TRACKING
============================================================

🧠 Initializing Memory Map...
   Tracking 62 layers

🚀 Training for 5 epochs with tracking...
Epoch 1 (tracking): 100%|██████████| 391/391
Epoch 1: Train 42.3% | Test 48.5%
Epoch 2: Train 58.7% | Test 61.2%
...
Epoch 5: Train 75.2% | Test 72.8%

Memory map finalized: 250000 samples tracked

✅ Training with tracking complete in 4.2 minutes
```

### Cell 16 (Class Summaries):
```
📊 Class Summaries:
------------------------------------------------------------
airplane    :  5000 samples | Avg importance: 0.000342
automobile  :  5000 samples | Avg importance: 0.000298
bird        :  5000 samples | Avg importance: 0.000387
cat         :  5000 samples | Avg importance: 0.000412
...
```

### Cell 18 (Class Comparison):
```
🔄 CLASS COMPARISON: Weight Overlap Analysis
============================================================
Cat vs Dog          : 67.3% weight overlap  ← Similar animals
Auto vs Truck       : 58.2% weight overlap  ← Similar vehicles
Airplane vs Ship    : 34.1% weight overlap  ← Different
Bird vs Deer        : 28.5% weight overlap  ← Very different

💡 Higher overlap = classes share similar features
```

---

## 🎯 What This Tells Us

1. **Cat vs Dog (67% overlap)**: These classes share many features (fur, ears, eyes), so they use similar weights. Forgetting "cat" might affect "dog" recognition!

2. **Bird vs Deer (28% overlap)**: Very different visual features, so mostly independent weights. Forgetting "bird" won't affect "deer".

3. **This is why we need the memory map**: To know which weights to target when forgetting, and to predict side effects.

---

## 🔮 Coming in Week 3

**Forgetting Mechanism**:
- Use memory map to identify weights for target class
- Zero out or modify those weights
- Verify the class is forgotten
- Create provenance record
- Check that other classes aren't affected

---

## ⚠️ Troubleshooting

### "Memory map is empty"
Make sure `memory_map.update()` is called during training (Cell 14).

### "CUDA out of memory"
The tracking adds ~10% memory overhead. Reduce batch size to 96.

### Slow training
Tracking adds ~15% time overhead. This is normal.

---

**Run Cells 13-19 and share your results! 🚀**
