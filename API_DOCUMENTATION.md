# 🔌 ASL Word Recognition - REST API Documentation

## 📋 Overview

This is a RESTful API for the ASL Word Recognition system. It allows you to integrate sign language recognition into your applications programmatically.

---

## 🚀 Quick Start

### Start the API Server

```batch
run_api.bat
```

Or manually:
```batch
.venv\Scripts\activate
python app_flask.py
```

The API will be available at: **http://localhost:5000**

---

## 📡 API Endpoints

### 1. Health Check

Check if the API is running and the model is loaded.

**Endpoint:** `GET /api/health`

**Response:**
```json
{
  "status": "ok",
  "model_loaded": true,
  "device": "cpu",
  "version": "1.0.0"
}
```

**Example:**
```bash
curl http://localhost:5000/api/health
```

---

### 2. Get Model Information

Retrieve information about the trained model.

**Endpoint:** `GET /api/model/info`

**Response:**
```json
{
  "architecture": "3D ResNet-18",
  "num_classes": 10,
  "classes": ["bad", "good", "hello", "help", "no", "please", "sorry", "stop", "thanks", "yes"],
  "epoch": 15,
  "val_loss": 0.2345,
  "val_acc": 0.9567,
  "config": {
    "num_classes": 10,
    "num_frames": 16,
    "img_size": 112
  }
}
```

**Example:**
```bash
curl http://localhost:5000/api/model/info
```

---

### 3. Predict Sign from Video

Upload a video file and get a prediction.

**Endpoint:** `POST /api/predict`

**Content-Type:** `multipart/form-data`

**Parameters:**
- `video` (file): Video file (MP4, AVI, MOV, MKV)

**Response:**
```json
{
  "success": true,
  "prediction": "hello",
  "confidence": 0.9234,
  "all_probabilities": {
    "hello": 0.9234,
    "thanks": 0.0432,
    "help": 0.0198,
    "yes": 0.0067,
    "good": 0.0045,
    "stop": 0.0012,
    "no": 0.0008,
    "sorry": 0.0003,
    "please": 0.0001,
    "bad": 0.0000
  }
}
```

**Example (cURL):**
```bash
curl -X POST -F "video=@path/to/video.mp4" http://localhost:5000/api/predict
```

**Example (Python):**
```python
import requests

url = "http://localhost:5000/api/predict"
files = {"video": open("sign.mp4", "rb")}

response = requests.post(url, files=files)
result = response.json()

print(f"Predicted: {result['prediction']}")
print(f"Confidence: {result['confidence']:.2%}")
```

**Example (JavaScript/Fetch):**
```javascript
const formData = new FormData();
formData.append('video', videoFile);

fetch('http://localhost:5000/api/predict', {
  method: 'POST',
  body: formData
})
.then(response => response.json())
.then(data => {
  console.log('Prediction:', data.prediction);
  console.log('Confidence:', data.confidence);
});
```

---

## 🔐 Error Responses

### 400 Bad Request
```json
{
  "error": "No video file provided"
}
```

### 500 Internal Server Error
```json
{
  "error": "Model not loaded"
}
```

---

## 📊 Response Fields

### Predict Endpoint Fields:

| Field | Type | Description |
|-------|------|-------------|
| `success` | boolean | Whether prediction was successful |
| `prediction` | string | The predicted ASL word |
| `confidence` | float | Confidence score (0-1) |
| `all_probabilities` | object | Probability for each class |

---

## 🧪 Testing the API

### Using cURL

1. **Health Check:**
```bash
curl http://localhost:5000/api/health
```

2. **Get Model Info:**
```bash
curl http://localhost:5000/api/model/info
```

3. **Predict from Video:**
```bash
curl -X POST \
  -F "video=@test_video.mp4" \
  http://localhost:5000/api/predict
```

### Using Python

```python
import requests
import json

# Base URL
base_url = "http://localhost:5000"

# 1. Health Check
response = requests.get(f"{base_url}/api/health")
print("Health:", response.json())

# 2. Model Info
response = requests.get(f"{base_url}/api/model/info")
print("Model:", json.dumps(response.json(), indent=2))

# 3. Predict
with open("video.mp4", "rb") as f:
    files = {"video": f}
    response = requests.post(f"{base_url}/api/predict", files=files)
    result = response.json()
    
    if result.get("success"):
        print(f"\nPrediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.2%}")
        
        print("\nAll Probabilities:")
        for word, prob in result['all_probabilities'].items():
            print(f"  {word}: {prob:.2%}")
    else:
        print(f"Error: {result.get('error')}")
```

### Using Postman

1. Create a new POST request to `http://localhost:5000/api/predict`
2. Go to "Body" tab
3. Select "form-data"
4. Add key: `video`, Type: `File`
5. Choose your video file
6. Click "Send"

---

## 🔧 Configuration

### Change Port

Edit `app_flask.py`:
```python
app.run(
    host='0.0.0.0',
    port=8080,  # Change this
    debug=False
)
```

### Enable Debug Mode

```python
app.run(
    host='0.0.0.0',
    port=5000,
    debug=True  # Enable debug mode
)
```

### CORS Settings

CORS is enabled by default for all origins. To restrict:

```python
from flask_cors import CORS

CORS(app, resources={
    r"/api/*": {
        "origins": ["http://localhost:3000", "https://yourdomain.com"]
    }
})
```

---

## 🌐 Integration Examples

### React Application

```jsx
import React, { useState } from 'react';

function ASLPredictor() {
  const [result, setResult] = useState(null);
  
  const handleFileUpload = async (event) => {
    const file = event.target.files[0];
    const formData = new FormData();
    formData.append('video', file);
    
    const response = await fetch('http://localhost:5000/api/predict', {
      method: 'POST',
      body: formData
    });
    
    const data = await response.json();
    setResult(data);
  };
  
  return (
    <div>
      <input type="file" accept="video/*" onChange={handleFileUpload} />
      {result && (
        <div>
          <h3>Prediction: {result.prediction}</h3>
          <p>Confidence: {(result.confidence * 100).toFixed(2)}%</p>
        </div>
      )}
    </div>
  );
}
```

### Node.js/Express Backend

```javascript
const express = require('express');
const axios = require('axios');
const FormData = require('form-data');
const fs = require('fs');

const app = express();

app.post('/predict-sign', async (req, res) => {
  const formData = new FormData();
  formData.append('video', fs.createReadStream(req.file.path));
  
  try {
    const response = await axios.post('http://localhost:5000/api/predict', formData, {
      headers: formData.getHeaders()
    });
    
    res.json(response.data);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.listen(3000);
```

---

## 📈 Performance

- **Average Response Time**: 2-3 seconds per video
- **Max File Size**: No hard limit (depends on server)
- **Supported Formats**: MP4, AVI, MOV, MKV
- **Concurrent Requests**: Single model instance (sequential processing)

---

## 🔒 Security Considerations

⚠️ **Important**: This API is designed for development/testing. For production:

1. **Add Authentication**: Implement API keys or OAuth
2. **Rate Limiting**: Prevent abuse
3. **File Size Limits**: Restrict upload sizes
4. **Input Validation**: Validate video format and content
5. **HTTPS**: Use SSL certificates
6. **Error Handling**: Don't expose internal errors

---

## 🐛 Troubleshooting

### Model Not Loading
```bash
# Check if model file exists
ls models/best_model.pth

# Train the model
python 4_train_model_quick.py
```

### Port Already in Use
```bash
# Find process using port 5000
netstat -ano | findstr :5000

# Kill the process
taskkill /PID <PID> /F
```

### CORS Errors
- Make sure `flask-cors` is installed
- Check browser console for specific CORS issues
- Add your domain to allowed origins

---

## 📚 Additional Resources

- **API Testing Tool**: [Postman](https://www.postman.com/)
- **API Documentation**: [Swagger/OpenAPI](https://swagger.io/)
- **Flask Documentation**: [Flask Docs](https://flask.palletsprojects.com/)

---

Made with 🤟 | ASL Word Recognition API | 2025
