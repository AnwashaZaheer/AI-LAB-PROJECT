# Machine Learning / NLP

import os
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, get_cosine_schedule_with_warmup
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from imblearn.over_sampling import RandomOverSampler
from torchviz import make_dot
from collections import Counter
import pickle

# 1. Load the dataset from CSV
print("Loading datasets...")

try:
    train_df = pd.read_csv("sentiments_dataset/train.csv", encoding='latin-1').dropna(subset=['text', 'sentiment'])
    test_df = pd.read_csv("sentiments_dataset/test.csv", encoding='latin-1').dropna(subset=['text', 'sentiment'])
except FileNotFoundError:
    print("Error: Could not find train.csv or test.csv in 'sentiments_dataset' folder.")
    exit()

train_texts = train_df['text'].astype(str).tolist()
train_labels = train_df['sentiment'].astype(str).tolist()

test_texts = test_df['text'].astype(str).tolist()
test_labels = test_df['sentiment'].astype(str).tolist()

print("Training class distribution before oversampling:", Counter(train_labels))
print("Testing class distribution:", Counter(test_labels))

# 2. Oversample the minority class
oversampler = RandomOverSampler(random_state=42)

train_texts_resampled, train_labels_resampled = oversampler.fit_resample(
    np.array(train_texts).reshape(-1, 1), train_labels
)

train_texts_resampled = train_texts_resampled.flatten()

print("Training class distribution after oversampling:", Counter(train_labels_resampled))

# 2.5 Limit to a subset for fast demonstration (University Project mode)
SUBSET_SIZE = 1000
subset_indices = []
for label in Counter(train_labels_resampled).keys():
    indices = [i for i, l in enumerate(train_labels_resampled) if l == label]
    subset_indices.extend(indices[:SUBSET_SIZE])

train_texts_resampled = [train_texts_resampled[i] for i in subset_indices]
train_labels_resampled = [train_labels_resampled[i] for i in subset_indices]
print(f"Reduced training data to {len(train_texts_resampled)} samples for faster execution.")

# 3. Tokenize the data using BART tokenizer
model_name = "facebook/bart-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def preprocess_data(texts, labels, tokenizer):
    inputs = tokenizer(
        [f"classify sentiment: {text}" for text in texts],
        truncation=True,
        padding=True,
        max_length=128,  # Reduced max_length for faster training on tweets
        return_tensors="pt"
    )

    targets = tokenizer(
        labels,
        truncation=True,
        padding=True,
        max_length=10,
        return_tensors="pt"
    )

    return inputs, targets

print("Tokenizing training data...")
train_encodings, train_targets = preprocess_data(train_texts_resampled, train_labels_resampled, tokenizer)

print("Tokenizing testing data...")
test_encodings, test_targets = preprocess_data(test_texts, test_labels, tokenizer)

# 4. Prepare custom Dataset
class SentimentDataset(Dataset):
    def __init__(self, encodings, targets):
        self.encodings = encodings
        self.targets = targets

    def __len__(self):
        return self.targets['input_ids'].shape[0]

    def __getitem__(self, idx):
        item = {key: self.encodings[key][idx] for key in self.encodings.keys()}
        item['labels'] = self.targets['input_ids'][idx]
        return item

train_dataset = SentimentDataset(train_encodings, train_targets)
test_dataset = SentimentDataset(test_encodings, test_targets)

# 5. Create DataLoader
train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=16)

# 6. Load the BART model
print("Loading model...")
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
model.to(device)

# 7. Optimizer and Scheduler
optimizer = AdamW(model.parameters(), lr=2e-5)
num_epochs = 3 # Increased epochs for better accuracy.
total_steps = len(train_loader) * num_epochs

scheduler = get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(0.1 * total_steps),
    num_training_steps=total_steps
)

# Helpers
def calculate_accuracy(labels, preds):
    return accuracy_score(labels, preds)

def plot_confusion_matrix(labels, preds, title="Confusion Matrix"):
    classes = ["negative", "neutral", "positive"]
    cm = confusion_matrix(labels, preds, labels=classes)

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=classes, yticklabels=classes
    )
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(title)
    plt.savefig("confusion_matrix.png")
    print(f"Confusion matrix saved to {title}.png")
    plt.close()

def normalize_prediction(text):
    text = text.strip().lower()
    if "negative" in text: return "negative"
    if "positive" in text: return "positive"
    return "neutral"

# 8. Training loop
best_model_saved = False
classes_list = ["negative", "neutral", "positive"]

print("Starting training loop...")
for epoch in range(num_epochs):
    print(f"\nEpoch {epoch + 1}/{num_epochs}")
    model.train()
    total_loss = 0

    for step, batch in enumerate(train_loader):
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item()
        
        if step % 100 == 0:
            print(f"  Step {step}/{len(train_loader)} - Loss: {loss.item():.4f}")

    train_loss = total_loss / len(train_loader)
    print(f"Train loss: {train_loss:.4f}")

    model.eval()
    train_preds_raw, train_labels_decoded = [], []
    val_preds_raw, val_labels_decoded = [], []

    with torch.no_grad():
        print("Evaluating validation set...")
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            outputs = model.generate(input_ids=input_ids, attention_mask=attention_mask, max_length=10)
            
            val_preds_raw.extend([tokenizer.decode(g, skip_special_tokens=True) for g in outputs])
            val_labels_decoded.extend([tokenizer.decode(l, skip_special_tokens=True) for l in batch['labels']])

    val_preds = [normalize_prediction(pred) for pred in val_preds_raw]
    val_labels_norm = [normalize_prediction(label) for label in val_labels_decoded]

    val_accuracy = calculate_accuracy(val_labels_norm, val_preds)
    print(f"Validation Accuracy: {val_accuracy:.4f}")

    print("Validation Classification Report:")
    print(classification_report(val_labels_norm, val_preds, labels=classes_list, zero_division=0))

    plot_confusion_matrix(val_labels_norm, val_preds, title=f"Validation_Confusion_Matrix_Epoch_{epoch+1}")

    # Save model locally if it performs well
    if val_accuracy >= 0.85 and not best_model_saved:
        save_path = "bart_sentiment_model.pt"
        torch.save(model.state_dict(), save_path)
        best_model_saved = True
        print(f"Model saved locally to {save_path}!")

    # Final save to ensure project completeness
    final_save_path = "final_sentiment_model.pt"
    torch.save(model.state_dict(), final_save_path)
    print(f"Final model saved to {final_save_path}")

    # Also save as .pkl
    final_pkl_path = "final_sentiment_model.pkl"
    with open(final_pkl_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Final model saved as: {final_pkl_path}")

# 9. Plot Model Architecture
def plot_model_architecture(model, tokenizer, device):
    dummy_texts = ["classify sentiment: This is a dummy text."]
    dummy_inputs = tokenizer(dummy_texts, truncation=True, padding=True, max_length=128, return_tensors="pt")
    input_ids = dummy_inputs['input_ids'].to(device)
    attention_mask = dummy_inputs['attention_mask'].to(device)

    outputs = model.model.encoder(input_ids=input_ids, attention_mask=attention_mask)
    dot = make_dot(outputs.last_hidden_state, params=dict(model.named_parameters()))
    dot.format = "png"

    try:
        dot.render("bart_encoder_architecture", view=False)
        print("Model architecture diagram saved as 'bart_encoder_architecture.png'.")
    except Exception as e:
        print(f"Graphviz error: {e}. Ensure Graphviz is installed on your system.")

if __name__ == "__main__":
    plot_model_architecture(model, tokenizer, device)
