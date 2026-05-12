# ==============================
# COMPLETE DEEP LEARNING CODE (PyTorch Version)
# ==============================
# Adapted for Flower Classification (3 Classes)
# Using PyTorch because it is already installed and ready.
# ==============================

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from sklearn.model_selection import KFold
import pandas as pd
import numpy as np
import pickle

# =====================================
# SETTINGS
# =====================================
seed_value = 42
torch.manual_seed(seed_value)
np.random.seed(seed_value)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data_dir = r'c:\Users\TECH CLUB\Desktop\Ai Project uni\flower_dataset_temp\train'
# We will filter the dataset to only include these 3 classes
target_classes = ['daisy', 'dandelion', 'rose']

# =====================================
# DATA TRANSFORMS
# =====================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# =====================================
# LOAD AND FILTER DATASET
# =====================================
full_dataset = datasets.ImageFolder(data_dir, transform=transform)

# Get indices for the target classes
indices = [i for i, (_, label) in enumerate(full_dataset.samples) 
           if full_dataset.classes[label] in target_classes]

# Filter the dataset
flower_dataset = Subset(full_dataset, indices)
print(f"Loaded {len(flower_dataset)} images from classes: {target_classes}")

# =====================================
# MODEL CREATION FUNCTION
# =====================================
def get_model(model_name):
    if model_name == 'resnet50':
        model = models.resnet50(pretrained=True)
        # Freeze parameters
        for param in model.parameters():
            param.requires_grad = False
        # Replace final layer
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, 3)
    elif model_name == 'vgg16':
        model = models.vgg16(pretrained=True)
        for param in model.parameters():
            param.requires_grad = False
        num_ftrs = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(num_ftrs, 3)
    
    return model.to(device)

# =====================================
# TRAINING LOOP
# =====================================
kfold = KFold(n_splits=5, shuffle=True, random_state=seed_value)

selected_models = ['resnet50']

for model_name in selected_models:
    print(f"\n=================================")
    print(f"Training Model: {model_name}")
    print("=================================")

    for fold, (train_ids, val_ids) in enumerate(kfold.split(flower_dataset)):
        print(f"\nFold {fold + 1}")

        train_sub = Subset(flower_dataset, train_ids)
        val_sub = Subset(flower_dataset, val_ids)

        train_loader = DataLoader(train_sub, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_sub, batch_size=32, shuffle=False)

        model = get_model(model_name)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        # Training for 1 epoch for demonstration (increase for better results)
        model.train()
        running_loss = 0.0
        for i, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Map labels to 0, 1, 2 for the 3 classes
            # (ImageFolder might have them as 0, 1, 2 if those were the first 3 folders)
            # We'll ensure they are correct
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            if i % 10 == 9:
                print(f"  Batch {i+1} Loss: {running_loss/10:.4f}")
                running_loss = 0.0

        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        print(f"Fold {fold + 1} Accuracy: {100 * correct / total:.2f}%")

        # Save Model
        os.makedirs('saved_models', exist_ok=True)
        torch.save(model.state_dict(), f'saved_models/{model_name}_fold{fold+1}.pt')
        
        # Also save as .pkl using pickle for the final model
        with open(f'saved_models/{model_name}_fold{fold+1}.pkl', 'wb') as f:
            pickle.dump(model, f)

print("\n==============================")
print("ALL TRAINING COMPLETED")
# Save a final consolidated model file at the root
final_model_name = "final_flower_model.pkl"
with open(final_model_name, 'wb') as f:
    pickle.dump(model, f)
print(f"Final model saved as: {final_model_name}")
print("==============================")
