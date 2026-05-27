# ============================================================
# FORGETFUL NETWORKS - GOOGLE COLAB NOTEBOOK
# ============================================================
# Copy each cell below into separate Colab cells
# Run cells in order (1, 2, 3, ...)
# ============================================================


# ════════════════════════════════════════════════════════════
# CELL 1: Mount Google Drive & Check GPU
# ════════════════════════════════════════════════════════════

!nvidia-smi

from google.colab import drive
drive.mount('/content/drive')

print("\n✅ Drive mounted!")


# ════════════════════════════════════════════════════════════
# CELL 2: Create Project Structure
# ════════════════════════════════════════════════════════════

import os

# ⚠️ MODIFY THIS PATH if needed
PROJECT_ROOT = "/content/drive/MyDrive/forgetful_networks"

dirs = [
    f"{PROJECT_ROOT}/models",
    f"{PROJECT_ROOT}/data", 
    f"{PROJECT_ROOT}/checkpoints",
    f"{PROJECT_ROOT}/memory_map",
]

for d in dirs:
    os.makedirs(d, exist_ok=True)
    open(f"{d}/__init__.py", 'w').close()

open(f"{PROJECT_ROOT}/__init__.py", 'w').close()
print(f"✅ Created project at: {PROJECT_ROOT}")


# ════════════════════════════════════════════════════════════
# CELL 3: Install Dependencies  
# ════════════════════════════════════════════════════════════

!pip install -q torch torchvision tqdm


# ════════════════════════════════════════════════════════════
# CELL 4: Create config.py
# ════════════════════════════════════════════════════════════

config_code = '''
import torch

class Config:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    data_root = '/content/data'
    num_classes = 10
    num_workers = 2
    batch_size = 128
    num_epochs = 100
    learning_rate = 0.1
    momentum = 0.9
    weight_decay = 5e-4
    use_amp = True
    checkpoint_dir = '/content/drive/MyDrive/forgetful_networks/checkpoints'
    save_freq = 10
    seed = 42

class DebugConfig(Config):
    num_epochs = 2
    save_freq = 1

def get_config(mode='default'):
    return DebugConfig() if mode == 'debug' else Config()
'''

with open(f"{PROJECT_ROOT}/config.py", 'w') as f:
    f.write(config_code)
print("✅ config.py created")


# ════════════════════════════════════════════════════════════
# CELL 5: Create models/resnet.py
# ════════════════════════════════════════════════════════════

resnet_code = '''
import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)

class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super().__init__()
        self.in_ch = 64
        
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], 1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], 2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], 2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], 2)
        self.linear = nn.Linear(512, num_classes)
        
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def _make_layer(self, block, out_ch, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for s in strides:
            layers.append(block(self.in_ch, out_ch, s))
            self.in_ch = out_ch
        return nn.Sequential(*layers)
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        return self.linear(out)

def ResNet18(num_classes=10):
    return ResNet(BasicBlock, [2,2,2,2], num_classes)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
'''

with open(f"{PROJECT_ROOT}/models/resnet.py", 'w') as f:
    f.write(resnet_code)
print("✅ models/resnet.py created")


# ════════════════════════════════════════════════════════════
# CELL 6: Create data/datasets.py
# ════════════════════════════════════════════════════════════

datasets_code = '''
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

def get_cifar10_loaders(batch_size=128, num_workers=2, data_root='./data'):
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    trainset = torchvision.datasets.CIFAR10(root=data_root, train=True, download=True, transform=transform_train)
    testset = torchvision.datasets.CIFAR10(root=data_root, train=False, download=True, transform=transform_test)
    
    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    return train_loader, test_loader

CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
'''

with open(f"{PROJECT_ROOT}/data/datasets.py", 'w') as f:
    f.write(datasets_code)
print("✅ data/datasets.py created")


# ════════════════════════════════════════════════════════════
# CELL 7: Verify Setup & Download Data
# ════════════════════════════════════════════════════════════

import sys
import torch

sys.path.insert(0, PROJECT_ROOT)

from config import get_config
from models.resnet import ResNet18, count_parameters
from data.datasets import get_cifar10_loaders

print("="*50)
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
print("="*50)

# Test model
model = ResNet18(num_classes=10)
print(f"ResNet-18 parameters: {count_parameters(model):,}")

# Download CIFAR-10
print("\nDownloading CIFAR-10...")
train_loader, test_loader = get_cifar10_loaders(batch_size=128, data_root='/content/data')
print(f"✅ Train batches: {len(train_loader)}, Test batches: {len(test_loader)}")


# ════════════════════════════════════════════════════════════
# CELL 8: Define Training Functions
# ════════════════════════════════════════════════════════════

import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from tqdm.notebook import tqdm
import time

def train_epoch(model, loader, criterion, optimizer, scaler, device, epoch):
    model.train()
    total_loss, correct, total = 0, 0, 0
    
    pbar = tqdm(loader, desc=f'Epoch {epoch}')
    for inputs, targets in pbar:
        inputs, targets = inputs.to(device), targets.to(device)
        
        with autocast():
            outputs = model(inputs)
            loss = criterion(outputs, targets)
        
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        pbar.set_postfix({'Loss': f'{total_loss/total:.3f}', 'Acc': f'{100.*correct/total:.1f}%'})
    
    return total_loss/len(loader), 100.*correct/total

def test(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    return total_loss/len(loader), 100.*correct/total

print("✅ Training functions ready!")


# ════════════════════════════════════════════════════════════
# CELL 9: 🚀 TRAIN THE MODEL
# ════════════════════════════════════════════════════════════

# ⚠️ Change to 'debug' for quick 2-epoch test
MODE = 'default'  # 'debug' = 2 epochs, 'default' = 100 epochs

cfg = get_config(MODE)
device = cfg.device

print("="*50)
print(f"MODE: {MODE} ({cfg.num_epochs} epochs)")
print(f"Device: {device}")
print(f"Batch size: {cfg.batch_size}")
print("="*50)

# Setup
torch.manual_seed(cfg.seed)
model = ResNet18(num_classes=10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=cfg.learning_rate, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.num_epochs)
scaler = GradScaler()

# History
history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
best_acc = 0

# Train!
start = time.time()
for epoch in range(1, cfg.num_epochs + 1):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, scaler, device, epoch)
    test_loss, test_acc = test(model, test_loader, criterion, device)
    scheduler.step()
    
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['test_loss'].append(test_loss)
    history['test_acc'].append(test_acc)
    
    print(f"Epoch {epoch}: Train {train_acc:.1f}% | Test {test_acc:.1f}%")
    
    if test_acc > best_acc:
        best_acc = test_acc
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'accuracy': test_acc
        }, f"{cfg.checkpoint_dir}/best_model.pth")
        print(f"  💾 New best model saved!")

print(f"\n✅ Training complete in {(time.time()-start)/60:.1f} minutes")
print(f"🏆 Best accuracy: {best_acc:.2f}%")


# ════════════════════════════════════════════════════════════
# CELL 10: Plot Results
# ════════════════════════════════════════════════════════════

import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history['train_loss'], label='Train')
ax1.plot(history['test_loss'], label='Test')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Loss')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(history['train_acc'], label='Train')
ax2.plot(history['test_acc'], label='Test')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy (%)')
ax2.set_title('Accuracy')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f"{cfg.checkpoint_dir}/training_curves.png")
plt.show()

print(f"📊 Saved to: {cfg.checkpoint_dir}/training_curves.png")


# ════════════════════════════════════════════════════════════
# CELL 11: Per-Class Accuracy
# ════════════════════════════════════════════════════════════

from data.datasets import CIFAR10_CLASSES

# Load best model
ckpt = torch.load(f"{cfg.checkpoint_dir}/best_model.pth")
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

class_correct = [0]*10
class_total = [0]*10

with torch.no_grad():
    for inputs, targets in test_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        _, predicted = outputs.max(1)
        
        for i in range(targets.size(0)):
            label = targets[i].item()
            class_correct[label] += (predicted[i] == label).item()
            class_total[label] += 1

print("\n📊 Per-Class Accuracy:")
print("-"*40)
for i, name in enumerate(CIFAR10_CLASSES):
    acc = 100 * class_correct[i] / class_total[i]
    bar = "█" * int(acc//5) + "░" * (20 - int(acc//5))
    print(f"{name:12s} {bar} {acc:.1f}%")


# ════════════════════════════════════════════════════════════
# CELL 12: Save Final Model & Summary
# ════════════════════════════════════════════════════════════

import json

# Save history
with open(f"{cfg.checkpoint_dir}/history.json", 'w') as f:
    json.dump(history, f)

# Save final model
torch.save({
    'model_state_dict': model.state_dict(),
    'accuracy': best_acc
}, f"{cfg.checkpoint_dir}/final_model.pth")

print("="*50)
print("✅ ALL FILES SAVED")
print("="*50)
print(f"📁 {cfg.checkpoint_dir}/best_model.pth")
print(f"📁 {cfg.checkpoint_dir}/final_model.pth")
print(f"📁 {cfg.checkpoint_dir}/training_curves.png")
print(f"📁 {cfg.checkpoint_dir}/history.json")
print("="*50)
print(f"\n🎉 Week 1 Complete! Best accuracy: {best_acc:.2f}%")
print("Next: Week 2 - Memory Map Tracking")
