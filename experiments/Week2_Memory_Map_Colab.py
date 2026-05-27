# ============================================================
# WEEK 2: MEMORY MAP TRACKING
# ============================================================
# Add these cells AFTER your Week 1 cells
# These cells implement tracking of which weights encode which samples
# ============================================================


# ════════════════════════════════════════════════════════════
# CELL 13: Create memory_map/tracker.py
# ════════════════════════════════════════════════════════════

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
    
    Storage structure:
    - class_to_weights: {class_id: {layer_name: importance_scores}}
    - Importance is measured via gradient magnitude during training
    """
    
    def __init__(self, model, device='cuda', track_by='class'):
        """
        Args:
            model: PyTorch model to track
            device: cuda or cpu
            track_by: 'class' (aggregate by class) or 'sample' (per-sample)
        """
        self.device = device
        self.track_by = track_by
        
        # Initialize storage for each class
        self.class_importance = defaultdict(lambda: defaultdict(lambda: None))
        self.class_counts = defaultdict(int)
        
        # Store layer names and shapes for reference
        self.layer_info = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.layer_info[name] = {
                    'shape': list(param.shape),
                    'numel': param.numel()
                }
        
        # Running statistics
        self.total_samples_tracked = 0
        
    def update(self, model, inputs, targets, loss):
        """
        Update importance scores based on current batch.
        Call this during training after loss.backward().
        
        Args:
            model: The model (with gradients computed)
            inputs: Input batch
            targets: Target labels
            loss: Computed loss (already backpropagated)
        """
        # Get unique classes in this batch
        unique_classes = targets.unique().tolist()
        
        for class_id in unique_classes:
            # Get mask for samples of this class
            class_mask = (targets == class_id)
            class_count = class_mask.sum().item()
            
            if class_count == 0:
                continue
            
            # For each parameter, accumulate gradient importance
            for name, param in model.named_parameters():
                if param.grad is not None:
                    # Gradient magnitude as importance proxy
                    grad_importance = param.grad.abs().detach().cpu()
                    
                    # Initialize if first time
                    if self.class_importance[class_id][name] is None:
                        self.class_importance[class_id][name] = torch.zeros_like(grad_importance)
                    
                    # Accumulate (weighted by number of samples in batch)
                    self.class_importance[class_id][name] += grad_importance * class_count
            
            self.class_counts[class_id] += class_count
        
        self.total_samples_tracked += targets.size(0)
    
    def finalize(self):
        """
        Normalize accumulated importance scores.
        Call this after training completes.
        """
        for class_id in self.class_importance:
            count = self.class_counts[class_id]
            if count > 0:
                for name in self.class_importance[class_id]:
                    if self.class_importance[class_id][name] is not None:
                        self.class_importance[class_id][name] /= count
        
        print(f"Memory map finalized: {self.total_samples_tracked} samples tracked")
        print(f"Classes tracked: {list(self.class_importance.keys())}")
    
    def get_important_weights(self, class_id, layer_name=None, top_k=1000):
        """
        Get the most important weights for a given class.
        
        Args:
            class_id: Which class to query
            layer_name: Specific layer (None = all layers)
            top_k: Number of top weights to return
            
        Returns:
            Dict of {layer_name: (indices, importance_scores)}
        """
        if class_id not in self.class_importance:
            raise ValueError(f"Class {class_id} not in memory map")
        
        results = {}
        
        layers_to_check = [layer_name] if layer_name else self.class_importance[class_id].keys()
        
        for name in layers_to_check:
            importance = self.class_importance[class_id][name]
            if importance is None:
                continue
            
            # Flatten and get top-k
            flat_importance = importance.flatten()
            k = min(top_k, flat_importance.numel())
            top_values, top_indices = torch.topk(flat_importance, k)
            
            results[name] = {
                'indices': top_indices.numpy(),
                'scores': top_values.numpy(),
                'shape': list(importance.shape)
            }
        
        return results
    
    def get_class_summary(self, class_id):
        """Get summary statistics for a class"""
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
                    'nonzero_ratio': (importance > 0).float().mean().item()
                }
        
        return summary
    
    def compare_classes(self, class_a, class_b, layer_name=None):
        """
        Compare weight importance between two classes.
        Useful for understanding which weights differentiate classes.
        
        Returns:
            overlap_ratio: How much the top weights overlap
            unique_to_a: Weights important only to class A
            unique_to_b: Weights important only to class B
        """
        weights_a = self.get_important_weights(class_a, layer_name, top_k=1000)
        weights_b = self.get_important_weights(class_b, layer_name, top_k=1000)
        
        comparison = {}
        
        for name in weights_a:
            if name not in weights_b:
                continue
            
            indices_a = set(weights_a[name]['indices'].tolist())
            indices_b = set(weights_b[name]['indices'].tolist())
            
            overlap = indices_a & indices_b
            unique_a = indices_a - indices_b
            unique_b = indices_b - indices_a
            
            comparison[name] = {
                'overlap_ratio': len(overlap) / len(indices_a) if indices_a else 0,
                'unique_to_a': len(unique_a),
                'unique_to_b': len(unique_b),
                'overlap_count': len(overlap)
            }
        
        return comparison
    
    def save(self, path):
        """Save memory map to disk"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # Convert to serializable format
        data = {
            'layer_info': self.layer_info,
            'class_counts': dict(self.class_counts),
            'total_samples': self.total_samples_tracked,
            'class_importance': {}
        }
        
        for class_id in self.class_importance:
            data['class_importance'][class_id] = {}
            for name, tensor in self.class_importance[class_id].items():
                if tensor is not None:
                    data['class_importance'][class_id][name] = tensor.numpy().tolist()
        
        with open(path, 'w') as f:
            json.dump(data, f)
        
        print(f"Memory map saved to: {path}")
        # Also save as torch file for efficiency
        torch_path = path.replace('.json', '.pt')
        torch.save({
            'class_importance': dict(self.class_importance),
            'class_counts': dict(self.class_counts),
            'layer_info': self.layer_info,
            'total_samples': self.total_samples_tracked
        }, torch_path)
        print(f"Memory map (torch) saved to: {torch_path}")
    
    @classmethod
    def load(cls, path, model, device='cuda'):
        """Load memory map from disk"""
        torch_path = path.replace('.json', '.pt')
        
        if os.path.exists(torch_path):
            data = torch.load(torch_path)
            memory_map = cls(model, device)
            memory_map.class_importance = defaultdict(lambda: defaultdict(lambda: None), data['class_importance'])
            memory_map.class_counts = defaultdict(int, data['class_counts'])
            memory_map.layer_info = data['layer_info']
            memory_map.total_samples_tracked = data['total_samples']
            print(f"Memory map loaded from: {torch_path}")
            return memory_map
        else:
            raise FileNotFoundError(f"Memory map not found: {torch_path}")


class GradientTracker:
    """
    Hook-based gradient tracker for more efficient tracking.
    Attaches hooks to model layers to capture gradients.
    """
    
    def __init__(self, model):
        self.model = model
        self.gradients = {}
        self.hooks = []
        
    def register_hooks(self):
        """Register backward hooks on all layers"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                hook = param.register_hook(
                    lambda grad, n=name: self._save_gradient(n, grad)
                )
                self.hooks.append(hook)
    
    def _save_gradient(self, name, grad):
        self.gradients[name] = grad.detach().clone()
    
    def get_gradients(self):
        return self.gradients
    
    def clear(self):
        self.gradients = {}
    
    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
'''

# Write the file
memory_map_path = f"{PROJECT_ROOT}/memory_map/tracker.py"
with open(memory_map_path, 'w') as f:
    f.write(memory_map_code)

print(f"✅ Created: {memory_map_path}")


# ════════════════════════════════════════════════════════════
# CELL 14: Create Training with Memory Map Function
# ════════════════════════════════════════════════════════════

import sys
sys.path.insert(0, PROJECT_ROOT)

# Import new module
from memory_map.tracker import MemoryMap, GradientTracker

def train_epoch_with_tracking(model, loader, criterion, optimizer, scaler, 
                               device, epoch, memory_map=None):
    """
    Train for one epoch while tracking gradient importance.
    
    Args:
        model: PyTorch model
        loader: DataLoader
        criterion: Loss function
        optimizer: Optimizer
        scaler: GradScaler for mixed precision
        device: cuda/cpu
        epoch: Current epoch number
        memory_map: MemoryMap instance (optional)
    
    Returns:
        avg_loss, accuracy
    """
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    pbar = tqdm(loader, desc=f'Epoch {epoch} (tracking)')
    
    for batch_idx, (inputs, targets) in enumerate(pbar):
        inputs, targets = inputs.to(device), targets.to(device)
        
        # Forward pass with mixed precision
        with autocast():
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        
        # Backward pass
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        
        # === MEMORY MAP TRACKING ===
        if memory_map is not None:
            # Unscale gradients for accurate tracking
            scaler.unscale_(optimizer)
            memory_map.update(model, inputs, targets, loss)
        
        # Optimizer step
        scaler.step(optimizer)
        scaler.update()
        
        # Statistics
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


# ════════════════════════════════════════════════════════════
# CELL 15: Train with Memory Map Tracking (Quick Test - 5 epochs)
# ════════════════════════════════════════════════════════════

# Quick test with 5 epochs to verify tracking works
NUM_EPOCHS_TRACKING = 5  # Change to more for full training

print("="*60)
print("TRAINING WITH MEMORY MAP TRACKING")
print("="*60)

# Setup
torch.manual_seed(42)
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Fresh model
model_tracked = ResNet18(num_classes=10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model_tracked.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS_TRACKING)
scaler = GradScaler()

# Initialize Memory Map
print("\n🧠 Initializing Memory Map...")
memory_map = MemoryMap(model_tracked, device=device, track_by='class')
print(f"   Tracking {len(memory_map.layer_info)} layers")

# Training loop with tracking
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

# Finalize memory map
print("\n📊 Finalizing memory map...")
memory_map.finalize()

elapsed = time.time() - start_time
print(f"\n✅ Training with tracking complete in {elapsed/60:.1f} minutes")


# ════════════════════════════════════════════════════════════
# CELL 16: Explore the Memory Map
# ════════════════════════════════════════════════════════════

print("="*60)
print("🔍 EXPLORING MEMORY MAP")
print("="*60)

# Get summary for each class
print("\n📊 Class Summaries:")
print("-"*60)

from data.datasets import CIFAR10_CLASSES

for class_id in range(10):
    summary = memory_map.get_class_summary(class_id)
    if summary:
        # Get average importance across layers
        avg_importance = np.mean([
            v['mean_importance'] for v in summary['layers'].values()
        ])
        print(f"{CIFAR10_CLASSES[class_id]:12s}: {summary['sample_count']:5d} samples | "
              f"Avg importance: {avg_importance:.6f}")


# ════════════════════════════════════════════════════════════
# CELL 17: Visualize Important Weights for Each Class
# ════════════════════════════════════════════════════════════

import matplotlib.pyplot as plt

print("\n📊 Top Important Weights per Class")
print("="*60)

# Get top weights for each class
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
axes = axes.flatten()

for class_id in range(10):
    ax = axes[class_id]
    
    # Get important weights for final linear layer (most interpretable)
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

print(f"📊 Saved: {PROJECT_ROOT}/checkpoints/memory_map_visualization.png")


# ════════════════════════════════════════════════════════════
# CELL 18: Compare Classes - Which Weights Overlap?
# ════════════════════════════════════════════════════════════

print("\n🔄 CLASS COMPARISON: Weight Overlap Analysis")
print("="*60)

# Compare similar classes (cat vs dog, truck vs automobile)
comparisons = [
    (3, 5, 'Cat vs Dog'),      # Similar animals
    (1, 9, 'Auto vs Truck'),   # Similar vehicles
    (0, 8, 'Airplane vs Ship'), # Both transport
    (2, 4, 'Bird vs Deer'),    # Very different
]

for class_a, class_b, title in comparisons:
    comparison = memory_map.compare_classes(class_a, class_b, 'linear.weight')
    
    if 'linear.weight' in comparison:
        overlap = comparison['linear.weight']['overlap_ratio']
        print(f"{title:20s}: {overlap*100:.1f}% weight overlap")

print("\n💡 Higher overlap = classes share similar features")
print("   Lower overlap = classes use distinct weights")


# ════════════════════════════════════════════════════════════
# CELL 19: Save Memory Map
# ════════════════════════════════════════════════════════════

# Save memory map to Google Drive
memory_map_save_path = f"{PROJECT_ROOT}/memory_maps/cifar10_memory_map.json"
memory_map.save(memory_map_save_path)

print("\n✅ Memory Map Saved!")
print(f"   JSON: {memory_map_save_path}")
print(f"   Torch: {memory_map_save_path.replace('.json', '.pt')}")


# ════════════════════════════════════════════════════════════
# CELL 20: Full Training with Memory Map (Optional - Run if needed)
# ════════════════════════════════════════════════════════════

# Uncomment and run this cell for full 100-epoch training with tracking
# This will take ~60-70 minutes (slightly longer due to tracking overhead)

"""
NUM_EPOCHS_FULL = 100

print("="*60)
print("FULL TRAINING WITH MEMORY MAP TRACKING")
print("="*60)

# Fresh model and memory map
torch.manual_seed(42)
model_full = ResNet18(num_classes=10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model_full.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS_FULL)
scaler = GradScaler()

memory_map_full = MemoryMap(model_full, device=device)

history_tracked = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
best_acc = 0

start_time = time.time()

for epoch in range(1, NUM_EPOCHS_FULL + 1):
    train_loss, train_acc = train_epoch_with_tracking(
        model_full, train_loader, criterion, optimizer, scaler,
        device, epoch, memory_map=memory_map_full
    )
    test_loss, test_acc = test(model_full, test_loader, criterion, device)
    scheduler.step()
    
    history_tracked['train_loss'].append(train_loss)
    history_tracked['train_acc'].append(train_acc)
    history_tracked['test_loss'].append(test_loss)
    history_tracked['test_acc'].append(test_acc)
    
    print(f"Epoch {epoch}: Train {train_acc:.1f}% | Test {test_acc:.1f}%")
    
    if test_acc > best_acc:
        best_acc = test_acc
        torch.save({
            'epoch': epoch,
            'model_state_dict': model_full.state_dict(),
            'accuracy': test_acc
        }, f"{PROJECT_ROOT}/checkpoints/best_model_tracked.pth")
        print(f"  💾 New best: {test_acc:.2f}%")

# Finalize and save
memory_map_full.finalize()
memory_map_full.save(f"{PROJECT_ROOT}/memory_maps/cifar10_full_memory_map.json")

elapsed = time.time() - start_time
print(f"\\n✅ Full training complete in {elapsed/60:.1f} minutes")
print(f"🏆 Best accuracy: {best_acc:.2f}%")
"""

print("\n💡 To run full training with tracking, uncomment Cell 20")


# ════════════════════════════════════════════════════════════
# CELL 21: Week 2 Summary
# ════════════════════════════════════════════════════════════

print("="*60)
print("🎉 WEEK 2 COMPLETE: MEMORY MAP TRACKING")
print("="*60)

print("""
✅ What we built:
   1. MemoryMap class - tracks weight importance per class
   2. Training with tracking - captures gradients during training
   3. Importance analysis - which weights encode which classes
   4. Class comparison - measure weight overlap between classes

📁 Files created:
   - memory_map/tracker.py
   - memory_maps/cifar10_memory_map.json
   - memory_maps/cifar10_memory_map.pt
   - checkpoints/memory_map_visualization.png

🔮 Next (Week 3): FORGETTING MECHANISM
   - Use memory map to selectively forget classes
   - Implement weight zeroing based on importance
   - Create provenance records
   - Verify forgetting works

Ready for Week 3? Let me know!
""")
