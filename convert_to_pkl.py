import torch
from torchvision import models
from transformers import AutoModelForSeq2SeqLM
import torch.nn as nn
import pickle
import os

# Define the model architecture (must match the training script)
def get_model():
    model = models.resnet50(weights=None) # No need for pretrained weights since we load our own
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 3)
    return model

# Load the best fold (Fold 4 had the highest accuracy)
model_path = r'saved_models/resnet50_fold4.pt'
if os.path.exists(model_path):
    print(f"Loading weights from {model_path}...")
    model = get_model()
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    
    # Save as .pkl
    pkl_path = 'final_flower_model.pkl'
    with open(pkl_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Successfully created {pkl_path}")
    
    # Also save as .h5 (extension only, as PyTorch doesn't natively use HDF5 without extra libs)
    h5_path = 'final_flower_model.h5'
    torch.save(model.state_dict(), h5_path)
    print(f"Successfully created {h5_path} (Note: This is a PyTorch state_dict with .h5 extension)")
else:
    print(f"Error: {model_path} not found.")

# Convert NLP Model
nlp_model_path = 'final_sentiment_model.pt'
if os.path.exists(nlp_model_path):
    print(f"\nLoading NLP weights from {nlp_model_path}...")
    model_name = "facebook/bart-base"
    # Note: Loading the full model object might be slow due to size
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.load_state_dict(torch.load(nlp_model_path, map_location=torch.device('cpu')))
    
    # Save as .pkl
    nlp_pkl_path = 'final_sentiment_model.pkl'
    with open(nlp_pkl_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Successfully created {nlp_pkl_path}")
else:
    print(f"\nNLP model {nlp_model_path} not found. Skipping.")
