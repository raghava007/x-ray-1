"""
Training script for spine metastases detection model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import Tuple, List
import json
from model import SliceBasedDetector, SpineMetastasesDetector


class CTSliceDataset(Dataset):
    """
    Dataset for 2D CT slices
    """
    
    def __init__(self, image_paths: List[str], labels: List[int], transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        import cv2
        
        # Load image
        image = cv2.imread(self.image_paths[idx], cv2.IMREAD_GRAYSCALE)
        image = image.astype(np.float32) / 255.0
        
        # Add channel dimension
        image = np.expand_dims(image, axis=0)
        
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return torch.from_numpy(image).float(), torch.tensor(label, dtype=torch.long)


class Trainer:
    """
    Training manager for spine metastases detection
    """
    
    def __init__(self, model: nn.Module, device: str = 'cuda'):
        self.model = model.to(device)
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.criterion = nn.CrossEntropyLoss()
    
    def train_epoch(self, dataloader: DataLoader, optimizer: optim.Optimizer) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        
        for images, labels in tqdm(dataloader, desc="Training"):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            optimizer.zero_grad()
            logits, _ = self.model(images)
            loss = self.criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(dataloader)
    
    def validate(self, dataloader: DataLoader) -> Tuple[float, float]:
        """Validate model"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in tqdm(dataloader, desc="Validation"):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                logits, _ = self.model(images)
                loss = self.criterion(logits, labels)
                
                total_loss += loss.item()
                predictions = torch.argmax(logits, dim=1)
                correct += (predictions == labels).sum().item()
                total += labels.size(0)
        
        accuracy = correct / total if total > 0 else 0.0
        return total_loss / len(dataloader), accuracy
    
    def train(self, 
              train_loader: DataLoader,
              val_loader: DataLoader,
              num_epochs: int = 10,
              learning_rate: float = 0.001,
              save_dir: str = './checkpoints') -> dict:
        """
        Full training loop
        """
        Path(save_dir).mkdir(exist_ok=True, parents=True)
        
        optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
        
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_accuracy': []
        }
        
        best_acc = 0.0
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            
            train_loss = self.train_epoch(train_loader, optimizer)
            val_loss, val_acc = self.validate(val_loader)
            
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['val_accuracy'].append(val_acc)
            
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Val Accuracy: {val_acc:.4f}")
            
            scheduler.step(val_loss)
            
            # Save best model
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(self.model.state_dict(), 
                          Path(save_dir) / f'best_model_acc_{val_acc:.4f}.pt')
        
        # Save training history
        with open(Path(save_dir) / 'training_history.json', 'w') as f:
            json.dump(history, f, indent=2)
        
        return history
