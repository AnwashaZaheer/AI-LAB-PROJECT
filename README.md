# AI Project Uni

A comprehensive AI dashboard integrating multiple machine learning models including flower classification and sentiment analysis.

## Features

- **Flower Classification**: Identify various flower species using deep learning.
- **Sentiment Analysis**: Analyze text data to determine sentiment (Positive, Negative, Neutral).
- **Interactive Dashboard**: A modern web interface built with Flask, HTML, CSS, and JavaScript.

## Tech Stack

- **Backend**: Flask (Python)
- **Frontend**: HTML5, Vanilla CSS, JavaScript
- **Machine Learning**: TensorFlow/Keras, PyTorch, Scikit-learn
- **Dataset**: Custom flower and sentiment datasets

## Getting Started

### Prerequisites

- Python 3.x
- Virtual environment (`.venv`)

### Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the App

```bash
python app.py
```

## Note on Large Files

Large model files (`.h5`, `.pkl`, `.pt`) and datasets (`.zip`) are excluded from this repository due to GitHub file size limits. Please ensure you have the necessary models in the root directory before running the application.
