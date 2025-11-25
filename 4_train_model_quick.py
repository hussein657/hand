"""
4_train_model_quick.py - Quick Training Version for CPU

This is a lightweight version optimized for CPU training with:
- Smaller batch size
- Fewer epochs
- Faster data loading
- Progress monitoring

Perfect for testing on CPU before full GPU training.
"""

import os
import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models.video import r3d_18, R3D_18_Weights

from PIL import Image
from tqdm import tqdm

# ============================================================================
# QUICK TRAINING CONFIGURATION (CPU Optimized)
# ============================================================================

class Config:
    """Quick training configuration for CPU"""
    # Paths
    DATA_DIR = Path('./asl_dataset')
    FRAMES_DIR = DATA_DIR / 'frames'
    METADATA_DIR = DATA_DIR / 'metadata'
    MODELS_DIR = Path('./models')
    
    # Dataset files
    TRAIN_CSV = METADATA_DIR / 'train_index.csv'
    VAL_CSV = METADATA_DIR / 'val_index.csv'
    TEST_CSV = METADATA_DIR / 'test_index.csv'
    CLASS_MAPPING_JSON = METADATA_DIR / 'class_mapping.json'
    
    # Model settings (optimized for speed)
    NUM_FRAMES = 16
    IMG_SIZE = 112
    NUM_CLASSES = 10
    PRETRAINED = True
    
    # Training settings (fast training)
    BATCH_SIZE = 4  # Small batch for CPU
    NUM_EPOCHS = 20  # Fewer epochs
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4
    PATIENCE = 5  # Early stopping
    MIN_DELTA = 0.001
    
    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NUM_WORKERS = 0  # No parallel loading on CPU
    
    SEED = 42

# Create directories
Config.MODELS_DIR.mkdir(exist_ok=True)

# Set seeds
torch.manual_seed(Config.SEED)
np.random.seed(Config.SEED)

# ============================================================================
# DATASET
# ============================================================================

class ASLVideoDataset(Dataset):
    def __init__(self, csv_file, frames_dir, class_mapping, transform=None, num_frames=16):
        self.df = pd.read_csv(csv_file)
        self.frames_dir = Path(frames_dir)
        self.class_mapping = class_mapping
        self.transform = transform
        self.num_frames = num_frames
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        word = row['word']
        label = self.class_mapping[word]
        
        frame_folder = self.frames_dir / word / Path(row['video_path']).stem
        frame_files = sorted(frame_folder.glob('frame_*.jpg'))
        
        if len(frame_files) == 0:
            raise ValueError(f"No frames found in {frame_folder}")
        
        # Sample frames
        if len(frame_files) >= self.num_frames:
            indices = np.linspace(0, len(frame_files) - 1, self.num_frames, dtype=int)
            frame_files = [frame_files[i] for i in indices]
        else:
            while len(frame_files) < self.num_frames:
                frame_files.append(frame_files[-1])
        
        # Load frames
        frames = []
        for frame_path in frame_files:
            img = Image.open(frame_path).convert('RGB')
            if self.transform:
                img = self.transform(img)
            frames.append(img)
        
        frames = torch.stack(frames).permute(1, 0, 2, 3)  # (C, T, H, W)
        return frames, label

# ============================================================================
# MODEL
# ============================================================================

class ASL3DResNet(nn.Module):
    def __init__(self, num_classes=10, pretrained=True):
        super(ASL3DResNet, self).__init__()
        
        if pretrained:
            weights = R3D_18_Weights.KINETICS400_V1
            self.model = r3d_18(weights=weights)
        else:
            self.model = r3d_18(weights=None)
        
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, num_classes)
        )
    
    def forward(self, x):
        return self.model(x)

# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc='🏋️  Training', ncols=100)
    for frames, labels in pbar:
        frames, labels = frames.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(frames)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * frames.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({
            'loss': f'{loss.item():.3f}',
            'acc': f'{100*correct/total:.1f}%'
        })
    
    return running_loss / total, correct / total

def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='✅ Validation', ncols=100)
        for frames, labels in pbar:
            frames, labels = frames.to(device), labels.to(device)
            
            outputs = model(frames)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * frames.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.3f}',
                'acc': f'{100*correct/total:.1f}%'
            })
    
    return running_loss / total, correct / total

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*80)
    print("🚀 ASL WORD RECOGNITION - QUICK TRAINING")
    print("="*80)
    print(f"💻 Device: {Config.DEVICE}")
    print(f"📊 Batch Size: {Config.BATCH_SIZE}")
    print(f"📊 Epochs: {Config.NUM_EPOCHS}")
    print(f"⚡ Mode: CPU Optimized")
    print("="*80 + "\n")
    
    # Load class mapping
    print("📂 Loading data...")
    with open(Config.CLASS_MAPPING_JSON, 'r') as f:
        class_mapping = json.load(f)
    
    class_names = sorted(class_mapping.keys())
    Config.NUM_CLASSES = len(class_names)
    print(f"✅ Classes: {class_names}\n")
    
    # Transforms (minimal for speed)
    transform = transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.43216, 0.394666, 0.37645],
                           std=[0.22803, 0.22145, 0.216989])
    ])
    
    # Datasets
    train_dataset = ASLVideoDataset(Config.TRAIN_CSV, Config.FRAMES_DIR, 
                                    class_mapping, transform, Config.NUM_FRAMES)
    val_dataset = ASLVideoDataset(Config.VAL_CSV, Config.FRAMES_DIR, 
                                  class_mapping, transform, Config.NUM_FRAMES)
    test_dataset = ASLVideoDataset(Config.TEST_CSV, Config.FRAMES_DIR, 
                                   class_mapping, transform, Config.NUM_FRAMES)
    
    print(f"✅ Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}\n")
    
    # Dataloaders
    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, 
                             shuffle=True, num_workers=Config.NUM_WORKERS)
    val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, 
                           shuffle=False, num_workers=Config.NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, 
                            shuffle=False, num_workers=Config.NUM_WORKERS)
    
    # Model
    print("🏗️  Building model...")
    model = ASL3DResNet(num_classes=Config.NUM_CLASSES, pretrained=Config.PRETRAINED)
    model = model.to(Config.DEVICE)
    print(f"✅ Parameters: {sum(p.numel() for p in model.parameters()):,}\n")
    
    # Training setup
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE, 
                          weight_decay=Config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                     factor=0.5, patience=3, verbose=True)
    
    # Training loop
    print("="*80)
    print("🏋️  TRAINING START")
    print("="*80 + "\n")
    
    best_val_loss = float('inf')
    best_val_acc = 0.0
    patience_counter = 0
    best_epoch = 0
    
    start_time = time.time()
    
    for epoch in range(1, Config.NUM_EPOCHS + 1):
        print(f"\n{'='*80}")
        print(f"📅 Epoch {epoch}/{Config.NUM_EPOCHS}")
        print(f"{'='*80}")
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, 
                                           optimizer, Config.DEVICE)
        
        # Validate
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, Config.DEVICE)
        
        scheduler.step(val_loss)
        
        # Print summary
        print(f"\n📊 Results:")
        print(f"   Train: Loss={train_loss:.4f}, Acc={train_acc*100:.2f}%")
        print(f"   Val:   Loss={val_loss:.4f}, Acc={val_acc*100:.2f}%")
        
        # Check improvement
        if val_loss < (best_val_loss - Config.MIN_DELTA):
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0
            
            # Save model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'class_mapping': class_mapping,
                'config': {
                    'num_classes': Config.NUM_CLASSES,
                    'num_frames': Config.NUM_FRAMES,
                    'img_size': Config.IMG_SIZE
                }
            }, Config.MODELS_DIR / 'best_model.pth')
            
            print(f"   ✅ Best model saved!")
        else:
            patience_counter += 1
            print(f"   ⚠️  No improvement ({patience_counter}/{Config.PATIENCE})")
        
        # Early stopping
        if patience_counter >= Config.PATIENCE:
            print(f"\n⏹️  Early stopping at epoch {epoch}")
            break
    
    total_time = time.time() - start_time
    
    print("\n" + "="*80)
    print("✅ TRAINING COMPLETE!")
    print("="*80)
    print(f"⏱️  Time: {total_time/60:.1f} minutes")
    print(f"🏆 Best: Epoch {best_epoch}, Val Loss={best_val_loss:.4f}, Val Acc={best_val_acc*100:.2f}%")
    print("="*80 + "\n")
    
    # Test evaluation
    print("🎯 TESTING ON TEST SET...")
    checkpoint = torch.load(Config.MODELS_DIR / 'best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for frames, labels in tqdm(test_loader, desc='Testing'):
            frames, labels = frames.to(Config.DEVICE), labels.to(Config.DEVICE)
            outputs = model(frames)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    test_acc = correct / total
    
    print("\n" + "="*80)
    print("🎉 FINAL RESULTS")
    print("="*80)
    print(f"✅ Test Accuracy: {test_acc * 100:.2f}%")
    print(f"📁 Model saved: ./models/best_model.pth")
    print("="*80 + "\n")
    
    # Save summary
    summary = {
        'test_accuracy': float(test_acc),
        'best_val_accuracy': float(best_val_acc),
        'best_epoch': int(best_epoch),
        'training_time_minutes': float(total_time / 60),
        'num_classes': Config.NUM_CLASSES,
        'class_names': class_names
    }
    
    with open(Config.MODELS_DIR / 'training_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("✅ Done! You can now use the model for predictions.")
    print("   Load it with: torch.load('./models/best_model.pth')\n")

if __name__ == '__main__':
    main()
