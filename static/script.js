function showSection(section) {
    // Update Sidebar
    document.querySelectorAll('.nav-item').forEach(item => item.classList.remove('active'));
    event.target.closest('.nav-item').classList.add('active');

    // Update Sections
    document.querySelectorAll('section').forEach(sec => {
        sec.classList.remove('active-section');
        sec.classList.add('hidden-section');
    });

    const target = document.getElementById(`${section}-section`);
    target.classList.remove('hidden-section');
    target.classList.add('active-section');
}

// --- CHAT LOGIC ---
async function sendMessage() {
    const input = document.getElementById('chat-input');
    const message = input.value.trim();
    if (!message) return;

    appendMessage('user', message);
    input.value = '';

    try {
        const response = await fetch('/api/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message })
        });
        const data = await response.json();
        appendMessage('ai', data.response || "Error: " + data.error);
    } catch (err) {
        appendMessage('ai', "Failed to connect to backend.");
    }
}

function appendMessage(role, text) {
    const container = document.getElementById('chat-messages');
    const div = document.createElement('div');
    div.className = `message ${role}`;
    div.innerText = text;
    container.appendChild(div);
    container.scrollTop = container.scrollHeight;
}

function clearChat() {
    const container = document.getElementById('chat-messages');
    container.innerHTML = '<div class="message ai">Chat cleared. How else can I help?</div>';
}

// Handle Enter key in chat
document.getElementById('chat-input')?.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') sendMessage();
});

// --- VISION LOGIC ---
const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const previewContainer = document.getElementById('image-preview');
const previewImg = document.getElementById('preview-img');
const visionResult = document.getElementById('vision-result');

dropZone?.addEventListener('click', () => fileInput.click());

fileInput?.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        const reader = new FileReader();
        reader.onload = (re) => {
            previewImg.src = re.target.result;
            previewContainer.classList.remove('hidden');
            dropZone.classList.add('hidden');
        };
        reader.readAsDataURL(file);
    }
});

async function classifyImage() {
    const file = fileInput.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('image', file);

    visionResult.classList.add('hidden');
    
    try {
        const response = await fetch('/api/classify', {
            method: 'POST',
            body: formData
        });
        const data = await response.json();
        
        document.getElementById('flower-label').innerText = data.label.toUpperCase();
        document.getElementById('flower-confidence').style.width = data.confidence + '%';
        document.getElementById('confidence-text').innerText = `Confidence: ${data.confidence}%`;
        visionResult.classList.remove('hidden');
    } catch (err) {
        alert("Classification failed.");
    }
}

function resetVision() {
    fileInput.value = '';
    previewContainer.classList.add('hidden');
    visionResult.classList.add('hidden');
    dropZone.classList.remove('hidden');
}

// --- NLP LOGIC ---
async function analyzeSentiment() {
    const text = document.getElementById('sentiment-input').value.trim();
    if (!text) return;

    const resultDiv = document.getElementById('sentiment-result');
    const labelSpan = document.getElementById('sentiment-label');

    try {
        const response = await fetch('/api/sentiment', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text })
        });
        const data = await response.json();
        
        labelSpan.innerText = data.sentiment;
        resultDiv.classList.remove('hidden');
        
        // Color coding
        resultDiv.style.background = 
            data.sentiment === 'positive' ? 'rgba(34, 197, 94, 0.2)' :
            data.sentiment === 'negative' ? 'rgba(239, 68, 68, 0.2)' : 'rgba(255, 255, 255, 0.1)';
        resultDiv.style.color = 
            data.sentiment === 'positive' ? '#4ade80' :
            data.sentiment === 'negative' ? '#f87171' : '#fff';

    } catch (err) {
        alert("Sentiment analysis failed.");
    }
}

function resetNLP() {
    document.getElementById('sentiment-input').value = '';
    document.getElementById('sentiment-result').classList.add('hidden');
}
