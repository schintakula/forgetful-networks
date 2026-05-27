"""
Verify system setup and requirements for Forgetful Networks
Run this first to check if your system is ready
"""

import sys
import subprocess


def check_python_version():
    """Check Python version"""
    print("1. Checking Python version...")
    version = sys.version_info
    print(f"   Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("   ❌ Python 3.8+ required")
        return False
    else:
        print("   ✅ Python version OK")
        return True


def check_pytorch():
    """Check PyTorch installation"""
    print("\n2. Checking PyTorch...")
    try:
        import torch
        print(f"   PyTorch version: {torch.__version__}")
        print(f"   CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"   CUDA version: {torch.version.cuda}")
            print(f"   GPU count: {torch.cuda.device_count()}")
            
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                vram_gb = props.total_memory / 1024**3
                print(f"   GPU {i}: {props.name} ({vram_gb:.1f} GB VRAM)")
        
        print("   ✅ PyTorch OK")
        return True
    except ImportError:
        print("   ❌ PyTorch not installed")
        print("   Install: pip install torch torchvision")
        return False


def check_gpu_memory():
    """Check GPU memory"""
    print("\n3. Checking GPU memory...")
    try:
        import torch
        if not torch.cuda.is_available():
            print("   ⚠️  No CUDA GPU available")
            print("   Training will be slow on CPU")
            return False
        
        device = torch.device('cuda:0')
        props = torch.cuda.get_device_properties(device)
        total_memory = props.total_memory / 1024**3
        
        print(f"   Total VRAM: {total_memory:.1f} GB")
        
        if total_memory < 4:
            print("   ❌ Less than 4GB VRAM - may not work")
            return False
        elif total_memory < 8:
            print("   ⚠️  4-8GB VRAM - reduce batch size")
            return True
        elif total_memory >= 16:
            print("   ✅ 16GB+ VRAM - perfect for T4!")
            return True
        else:
            print("   ✅ 8-16GB VRAM - should work fine")
            return True
            
    except Exception as e:
        print(f"   ❌ Error checking GPU: {e}")
        return False


def check_system_ram():
    """Check system RAM"""
    print("\n4. Checking system RAM...")
    try:
        import psutil
        ram_gb = psutil.virtual_memory().total / 1024**3
        available_gb = psutil.virtual_memory().available / 1024**3
        
        print(f"   Total RAM: {ram_gb:.1f} GB")
        print(f"   Available: {available_gb:.1f} GB")
        
        if ram_gb < 8:
            print("   ❌ Less than 8GB RAM - may not work")
            return False
        elif ram_gb < 16:
            print("   ⚠️  8-16GB RAM - minimal, reduce workers")
            return True
        else:
            print("   ✅ 16GB+ RAM - ideal!")
            return True
            
    except ImportError:
        print("   ⚠️  psutil not installed, can't check RAM")
        print("   Install: pip install psutil")
        return True


def check_disk_space():
    """Check disk space"""
    print("\n5. Checking disk space...")
    try:
        import shutil
        total, used, free = shutil.disk_usage("/")
        free_gb = free / 1024**3
        
        print(f"   Free space: {free_gb:.1f} GB")
        
        if free_gb < 10:
            print("   ❌ Less than 10GB free - not enough")
            return False
        elif free_gb < 30:
            print("   ⚠️  10-30GB free - tight but workable")
            return True
        else:
            print("   ✅ 30GB+ free - plenty of space")
            return True
            
    except Exception as e:
        print(f"   ⚠️  Could not check disk space: {e}")
        return True


def check_dependencies():
    """Check required packages"""
    print("\n6. Checking dependencies...")
    
    required = {
        'torch': 'PyTorch',
        'torchvision': 'TorchVision',
        'numpy': 'NumPy',
        'matplotlib': 'Matplotlib',
        'sklearn': 'Scikit-learn',
    }
    
    optional = {
        'wandb': 'Weights & Biases (for logging)',
        'psutil': 'psutil (for monitoring)',
    }
    
    all_ok = True
    
    print("   Required packages:")
    for package, name in required.items():
        try:
            __import__(package)
            print(f"   ✅ {name}")
        except ImportError:
            print(f"   ❌ {name} - pip install {package}")
            all_ok = False
    
    print("\n   Optional packages:")
    for package, name in optional.items():
        try:
            __import__(package)
            print(f"   ✅ {name}")
        except ImportError:
            print(f"   ⚠️  {name} (optional)")
    
    return all_ok


def test_model_creation():
    """Test if we can create and run the model"""
    print("\n7. Testing model creation...")
    try:
        import torch
        from models.resnet import ResNet18
        
        model = ResNet18(num_classes=10)
        
        # Test forward pass
        x = torch.randn(2, 3, 32, 32)
        output = model(x)
        
        print(f"   Model created successfully")
        print(f"   Test output shape: {output.shape}")
        print("   ✅ Model works!")
        return True
        
    except Exception as e:
        print(f"   ❌ Error creating model: {e}")
        return False


def main():
    print("="*60)
    print("Forgetful Networks - System Verification")
    print("="*60)
    
    results = []
    results.append(check_python_version())
    results.append(check_pytorch())
    results.append(check_gpu_memory())
    results.append(check_system_ram())
    results.append(check_disk_space())
    results.append(check_dependencies())
    results.append(test_model_creation())
    
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    
    passed = sum(results)
    total = len(results)
    
    if passed == total:
        print(f"✅ All checks passed ({passed}/{total})")
        print("\nYou're ready to start training!")
        print("Run: python train_baseline.py")
    elif passed >= total - 2:
        print(f"⚠️  Most checks passed ({passed}/{total})")
        print("\nYou can proceed, but some features may not work")
    else:
        print(f"❌ Multiple issues found ({passed}/{total})")
        print("\nPlease fix the issues above before proceeding")
    
    print("="*60)


if __name__ == '__main__':
    main()
