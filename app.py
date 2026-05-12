import os
import torch
import pickle
import io
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from PIL import Image
from torchvision import transforms, models
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from google import genai

app = Flask(__name__)
CORS(app)

# =====================================
# CONFIGURATION
# =====================================
GEMINI_API_KEY = "AIzaSyD1F-WXe6r_GZDqCc95BB1nM9iOnzgE2TM"
client = genai.Client(api_key=GEMINI_API_KEY)

# =====================================
# LOAD MODELS
# =====================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Flower Classification Model
flower_classes = ['daisy', 'dandelion', 'rose']
def get_flower_model():
    model = models.resnet50(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 3)
    return model

print("Loading Flower Model...")
flower_model = get_flower_model()
try:
    # Try loading from .pt first (state_dict)
    flower_model.load_state_dict(torch.load('final_flower_model.h5', map_location=device))
except:
    # Fallback to pickle if needed (though state_dict is safer)
    try:
        with open('final_flower_model.pkl', 'rb') as f:
            flower_model = pickle.load(f)
    except Exception as e:
        print(f"Error loading flower model: {e}")

flower_model.to(device)
flower_model.eval()

# 2. NLP Sentiment Model
print("Loading Sentiment Model...")
sentiment_model_name = "facebook/bart-base"
sentiment_tokenizer = AutoTokenizer.from_pretrained(sentiment_model_name)
sentiment_model = AutoModelForSeq2SeqLM.from_pretrained(sentiment_model_name)
try:
    sentiment_model.load_state_dict(torch.load('final_sentiment_model.pt', map_location=device))
except Exception as e:
    print(f"Error loading sentiment model state dict: {e}. Using base model.")

sentiment_model.to(device)
sentiment_model.eval()

# =====================================
# UTILS
# =====================================
flower_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def normalize_sentiment(text):
    text = text.strip().lower()
    if "negative" in text: return "negative"
    if "positive" in text: return "positive"
    return "neutral"

# =====================================
# ROUTES
# =====================================
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.json
    user_message = data.get('message', '')
    
    try:
        chat_session = client.chats.create(model="gemini-flash-lite-latest")
        response = chat_session.send_message(user_message)
        return jsonify({"response": response.text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/classify', methods=['POST'])
def classify():
    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    
    file = request.files['image']
    img_bytes = file.read()
    image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    
    input_tensor = flower_transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = flower_model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
        confidence, predicted = torch.max(probabilities, 0)
        
        # Adjusted threshold: lowered to 70% to be more lenient for Dandelions
        threshold = 0.70 
        if confidence.item() < threshold:
            label = "Unknown"
            final_confidence = 0.0
        else:
            label = flower_classes[predicted.item()]
            final_confidence = round(confidence.item() * 100, 2)
    
    return jsonify({
        "label": label.upper() if label != "Unknown" else label,
        "confidence": final_confidence
    })

@app.route('/api/sentiment', methods=['POST'])
def sentiment():
    data = request.json
    text = data.get('text', '')
    
    inputs = sentiment_tokenizer(f"classify sentiment: {text}", return_tensors="pt", truncation=True, padding=True).to(device)
    
    with torch.no_grad():
        outputs = sentiment_model.generate(inputs['input_ids'], max_length=10)
        prediction_raw = sentiment_tokenizer.decode(outputs[0], skip_special_tokens=True)
        sentiment_label = normalize_sentiment(prediction_raw)
    
    return jsonify({"sentiment": sentiment_label})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
