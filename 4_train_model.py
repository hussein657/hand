"""
4_train_model.py - Train 3D ResNet Model for ASL Word Recognition

This script trains a 3D ResNet-18 model on the extracted frames dataset.
It includes:
- Custom PyTorch Dataset for loading frame sequences
- 3D ResNet-18 architecture with transfer learning
- Training loop with validation
- Early stopping and model checkpointing
- Evaluation metrics and confusion matrix
- Model saving for deployment

Author: AI Assistant
Date: 2025-11-24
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
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import seaborn as sns

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Training configuration"""
    # Paths
    DATA_DIR = Path('./asl_dataset')
    FRAMES_DIR = DATA_DIR / 'frames'
    METADATA_DIR = DATA_DIR / 'metadata'
    MODELS_DIR = Path('./models')
    RESULTS_DIR = Path('./results')
    
    # Dataset
    TRAIN_CSV = METADATA_DIR / 'train_index.csv'
    VAL_CSV = METADATA_DIR / 'val_index.csv'
    TEST_CSV = METADATA_DIR / 'test_index.csv'
    CLASS_MAPPING_JSON = METADATA_DIR / 'class_mapping.json'
    
    # Model
    NUM_FRAMES = 16  # Number of frames per video
    IMG_SIZE = 112  # Input size for 3D ResNet (112x112)
    NUM_CLASSES = 10  # Number of ASL words
    PRETRAINED = True  # Use pretrained weights from Kinetics-400
    
    # Training
    BATCH_SIZE = 8
    NUM_EPOCHS = 50
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 1e-4
    
    # Early stopping
    PATIENCE = 10  # Stop if no improvement for 10 epochs
    MIN_DELTA = 0.001  # Minimum change to qualify as improvement
    
    # Device
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    NUM_WORKERS = 2 if torch.cuda.is_available() else 0
    
    # Reproducibility
    SEED = 42

# Create necessary directories
Config.MODELS_DIR.mkdir(exist_ok=True)
Config.RESULTS_DIR.mkdir(exist_ok=True)

# Set random seeds
torch.manual_seed(Config.SEED)
np.random.seed(Config.SEED)

# ============================================================================
# DATASET CLASS
# ============================================================================

class ASLVideoDataset(Dataset):
    """
    PyTorch Dataset for loading ASL video frames.
    
    Each sample consists of 16 frames from a video clip.
    """
    
    def __init__(self, csv_file, frames_dir, class_mapping, transform=None, num_frames=16):
        """
        Args:
            csv_file: Path to CSV file with columns [video_path, word, label]
            frames_dir: Root directory containing frame folders
            class_mapping: Dictionary mapping word names to class indices
            transform: torchvision transforms to apply
            num_frames: Number of frames to load per video
        """
        self.df = pd.read_csv(csv_file)
        self.frames_dir = Path(frames_dir)
        self.class_mapping = class_mapping
        self.transform = transform
        self.num_frames = num_frames
        
        print(f"📊 Loaded {len(self.df)} samples")
        print(f"📊 Classes: {sorted(self.df['word'].unique())}")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        """
        Returns:
            frames: Tensor of shape (C, T, H, W) = (3, 16, 112, 112)
            label: Integer class label
        """
        row = self.df.iloc[idx]
        word = row['word']
        label = self.class_mapping[word]
        
        # Get frame folder path
        # Format: asl_dataset/frames/hello/hello_0000/
        frame_folder = self.frames_dir / word / Path(row['video_path']).stem
        
        # Load all frames
        frame_files = sorted(frame_folder.glob('frame_*.jpg'))
        
        if len(frame_files) == 0:
            raise ValueError(f"No frames found in {frame_folder}")
        
        # Sample exactly num_frames frames uniformly
        if len(frame_files) >= self.num_frames:
            # Uniform sampling
            indices = np.linspace(0, len(frame_files) - 1, self.num_frames, dtype=int)
            frame_files = [frame_files[i] for i in indices]
        else:
            # If fewer frames, repeat the last frame
            while len(frame_files) < self.num_frames:
                frame_files.append(frame_files[-1])
        
        # Load and transform frames
        frames = []
        for frame_path in frame_files:
            img = Image.open(frame_path).convert('RGB')
            if self.transform:
                img = self.transform(img)
            frames.append(img)
        
        # Stack frames: (T, C, H, W) -> (C, T, H, W)
        frames = torch.stack(frames)  # (T, C, H, W)
        frames = frames.permute(1, 0, 2, 3)  # (C, T, H, W)
        
        return frames, label

# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

class ASL3DResNet(nn.Module):
    """
    3D ResNet-18 model for ASL word recognition.
    
    Uses pretrained weights from Kinetics-400 and fine-tunes for ASL classification.
    """
    
    def __init__(self, num_classes=10, pretrained=True, dropout=0.5):
        super(ASL3DResNet, self).__init__()
        
        # Load pretrained 3D ResNet-18
        if pretrained:
            print("📥 Loading pretrained R3D-18 from Kinetics-400...")
            weights = R3D_18_Weights.KINETICS400_V1
            self.model = r3d_18(weights=weights)
        else:
            print("🔧 Initializing R3D-18 from scratch...")
            self.model = r3d_18(weights=None)
        
        # Replace final fully connected layer
        # Original: 512 -> 400 classes (Kinetics)
        # New: 512 -> num_classes (ASL words)
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, num_classes)
        )
        
        print(f"✅ Model created with {num_classes} output classes")
    
    def forward(self, x):
        """
        Args:
            x: Tensor of shape (B, C, T, H, W)
               B = batch size
               C = channels (3 for RGB)
               T = temporal frames (16)
               H, W = height, width (112x112)
        
        Returns:
            logits: Tensor of shape (B, num_classes)
        """
        return self.model(x)

# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc='Training', leave=False)
    for frames, labels in pbar:
        frames, labels = frames.to(device), labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(frames)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item() * frames.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100 * correct / total:.2f}%'
        })
    
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    
    return epoch_loss, epoch_acc

def validate_epoch(model, dataloader, criterion, device):
    """Validate for one epoch"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Validation', leave=False)
        for frames, labels in pbar:
            frames, labels = frames.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(frames)
            loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item() * frames.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })
    
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    
    return epoch_loss, epoch_acc, all_preds, all_labels

# ============================================================================
# EVALUATION FUNCTIONS
# ============================================================================

def evaluate_model(model, dataloader, device, class_names, save_dir):
    """Comprehensive model evaluation with metrics and visualizations"""
    model.eval()
    
    all_preds = []
    all_labels = []
    
    print("\n" + "="*80)
    print("🎯 EVALUATING MODEL ON TEST SET")
    print("="*80)
    
    with torch.no_grad():
        for frames, labels in tqdm(dataloader, desc='Testing'):
            frames, labels = frames.to(device), labels.to(device)
            outputs = model(frames)
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    
    print(f"\n✅ Test Accuracy: {accuracy * 100:.2f}%\n")
    
    # Classification report
    print("="*80)
    print("📊 CLASSIFICATION REPORT")
    print("="*80)
    report = classification_report(all_labels, all_preds, target_names=class_names)
    print(report)
    
    # Save classification report
    with open(save_dir / 'classification_report.txt', 'w') as f:
        f.write(f"Test Accuracy: {accuracy * 100:.2f}%\n\n")
        f.write(report)
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # Plot confusion matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names)
    plt.title('Confusion Matrix - ASL Word Recognition', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
    print(f"\n📊 Confusion matrix saved to {save_dir / 'confusion_matrix.png'}")
    
    # Per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    
    print("\n" + "="*80)
    print("📈 PER-CLASS ACCURACY")
    print("="*80)
    for i, (class_name, acc) in enumerate(zip(class_names, per_class_acc)):
        print(f"{class_name:>10s}: {acc * 100:>6.2f}%")
    
    return accuracy, cm, report

def plot_training_history(history, save_dir):
    """Plot training and validation curves"""
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss plot
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax2.plot(epochs, [acc * 100 for acc in history['train_acc']], 'b-', label='Train Acc', linewidth=2)
    ax2.plot(epochs, [acc * 100 for acc in history['val_acc']], 'r-', label='Val Acc', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'training_history.png', dpi=300, bbox_inches='tight')
    print(f"📈 Training history saved to {save_dir / 'training_history.png'}")

# ============================================================================
# MAIN TRAINING PIPELINE
# ============================================================================

def main():
    """Main training pipeline"""
    
    print("\n" + "="*80)
    print("🚀 ASL WORD RECOGNITION - MODEL TRAINING")
    print("="*80)
    print(f"📅 Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"💻 Device: {Config.DEVICE}")
    print(f"📊 Batch Size: {Config.BATCH_SIZE}")
    print(f"📊 Learning Rate: {Config.LEARNING_RATE}")
    print(f"📊 Epochs: {Config.NUM_EPOCHS}")
    print(f"📊 Patience: {Config.PATIENCE}")
    print("="*80 + "\n")
    
    # ========================================================================
    # STEP 1: Load class mapping
    # ========================================================================
    
    print("📂 Loading class mapping...")
    with open(Config.CLASS_MAPPING_JSON, 'r') as f:
        class_mapping = json.load(f)
    
    class_names = sorted(class_mapping.keys())
    Config.NUM_CLASSES = len(class_names)
    
    print(f"✅ Loaded {Config.NUM_CLASSES} classes: {class_names}\n")
    
    # ========================================================================
    # STEP 2: Create datasets and dataloaders
    # ========================================================================
    
    print("🔄 Creating datasets...")
    
    # Data transforms
    train_transform = transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.43216, 0.394666, 0.37645],
                           std=[0.22803, 0.22145, 0.216989])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((Config.IMG_SIZE, Config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.43216, 0.394666, 0.37645],
                           std=[0.22803, 0.22145, 0.216989])
    ])
    
    # Create datasets
    train_dataset = ASLVideoDataset(
        Config.TRAIN_CSV,
        Config.FRAMES_DIR,
        class_mapping,
        transform=train_transform,
        num_frames=Config.NUM_FRAMES
    )
    
    val_dataset = ASLVideoDataset(
        Config.VAL_CSV,
        Config.FRAMES_DIR,
        class_mapping,
        transform=val_transform,
        num_frames=Config.NUM_FRAMES
    )
    
    test_dataset = ASLVideoDataset(
        Config.TEST_CSV,
        Config.FRAMES_DIR,
        class_mapping,
        transform=val_transform,
        num_frames=Config.NUM_FRAMES
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    print(f"✅ Train samples: {len(train_dataset)}")
    print(f"✅ Val samples: {len(val_dataset)}")
    print(f"✅ Test samples: {len(test_dataset)}\n")
    
    # ========================================================================
    # STEP 3: Create model, loss, optimizer
    # ========================================================================
    
    print("🏗️  Building model...")
    model = ASL3DResNet(
        num_classes=Config.NUM_CLASSES,
        pretrained=Config.PRETRAINED
    )
    model = model.to(Config.DEVICE)
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        verbose=True
    )
    
    print(f"✅ Model parameters: {sum(p.numel() for p in model.parameters()):,}\n")
    
    # ========================================================================
    # STEP 4: Training loop
    # ========================================================================
    
    print("="*80)
    print("🏋️  STARTING TRAINING")
    print("="*80 + "\n")
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    # Early stopping
    best_val_loss = float('inf')
    best_val_acc = 0.0
    patience_counter = 0
    best_epoch = 0
    
    start_time = time.time()
    
    for epoch in range(1, Config.NUM_EPOCHS + 1):
        epoch_start = time.time()
        
        print(f"\n{'='*80}")
        print(f"📅 Epoch {epoch}/{Config.NUM_EPOCHS}")
        print(f"{'='*80}")
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, Config.DEVICE
        )
        
        # Validate
        val_loss, val_acc, _, _ = validate_epoch(
            model, val_loader, criterion, Config.DEVICE
        )
        
        # Update scheduler
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        epoch_time = time.time() - epoch_start
        
        # Print epoch summary
        print(f"\n📊 Epoch {epoch} Summary:")
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc * 100:.2f}%")
        print(f"   Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc * 100:.2f}%")
        print(f"   Time: {epoch_time:.1f}s")
        
        # Check for improvement
        improved = False
        if val_loss < (best_val_loss - Config.MIN_DELTA):
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            improved = True
            patience_counter = 0
            
            # Save best model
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
            
            print(f"   ✅ New best model saved! (Val Loss: {val_loss:.4f}, Val Acc: {val_acc * 100:.2f}%)")
        else:
            patience_counter += 1
            print(f"   ⚠️  No improvement. Patience: {patience_counter}/{Config.PATIENCE}")
        
        # Early stopping
        if patience_counter >= Config.PATIENCE:
            print(f"\n⏹️  Early stopping triggered at epoch {epoch}")
            print(f"   Best epoch: {best_epoch}")
            print(f"   Best val loss: {best_val_loss:.4f}")
            print(f"   Best val acc: {best_val_acc * 100:.2f}%")
            break
    
    total_time = time.time() - start_time
    
    print("\n" + "="*80)
    print("✅ TRAINING COMPLETE!")
    print("="*80)
    print(f"⏱️  Total training time: {total_time / 60:.1f} minutes")
    print(f"🏆 Best epoch: {best_epoch}")
    print(f"🏆 Best val loss: {best_val_loss:.4f}")
    print(f"🏆 Best val acc: {best_val_acc * 100:.2f}%")
    print("="*80 + "\n")
    
    # ========================================================================
    # STEP 5: Plot training history
    # ========================================================================
    
    plot_training_history(history, Config.RESULTS_DIR)
    
    # Save training history
    history_df = pd.DataFrame(history)
    history_df.to_csv(Config.RESULTS_DIR / 'training_history.csv', index=False)
    print(f"💾 Training history saved to {Config.RESULTS_DIR / 'training_history.csv'}\n")
    
    # ========================================================================
    # STEP 6: Load best model and evaluate on test set
    # ========================================================================
    
    print("🔄 Loading best model for evaluation...")
    checkpoint = torch.load(Config.MODELS_DIR / 'best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ Loaded model from epoch {checkpoint['epoch']}\n")
    
    # Evaluate on test set
    test_acc, cm, report = evaluate_model(
        model, test_loader, Config.DEVICE, class_names, Config.RESULTS_DIR
    )
    
    # ========================================================================
    # STEP 7: Save final summary
    # ========================================================================
    
    summary = {
        'training': {
            'total_epochs': len(history['train_loss']),
            'best_epoch': best_epoch,
            'best_val_loss': float(best_val_loss),
            'best_val_acc': float(best_val_acc),
            'training_time_minutes': total_time / 60
        },
        'evaluation': {
            'test_accuracy': float(test_acc),
            'num_classes': Config.NUM_CLASSES,
            'class_names': class_names
        },
        'model': {
            'architecture': '3D ResNet-18',
            'pretrained': Config.PRETRAINED,
            'num_frames': Config.NUM_FRAMES,
            'img_size': Config.IMG_SIZE,
            'total_parameters': sum(p.numel() for p in model.parameters())
        },
        'config': {
            'batch_size': Config.BATCH_SIZE,
            'learning_rate': Config.LEARNING_RATE,
            'weight_decay': Config.WEIGHT_DECAY,
            'patience': Config.PATIENCE
        }
    }
    
    with open(Config.RESULTS_DIR / 'training_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\n" + "="*80)
    print("🎉 ALL DONE!")
    print("="*80)
    print(f"📁 Model saved: {Config.MODELS_DIR / 'best_model.pth'}")
    print(f"📁 Results saved: {Config.RESULTS_DIR}")
    print(f"📊 Test Accuracy: {test_acc * 100:.2f}%")
    print("="*80 + "\n")
    
    print("🚀 Next steps:")
    print("   1. Check confusion matrix: ./results/confusion_matrix.png")
    print("   2. Check training curves: ./results/training_history.png")
    print("   3. Review classification report: ./results/classification_report.txt")
    print("   4. Use the model for inference: load './models/best_model.pth'")
    print("\n")

if __name__ == '__main__':
    main()
