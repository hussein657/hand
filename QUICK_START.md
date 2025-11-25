# 🚀 Quick Start Guide - ASL Word Recognition

## ⚡ Get Started in 5 Minutes!

### 📋 Prerequisites
- ✅ Windows PC
- ✅ Python 3.8+ installed
- ✅ 2GB free disk space

---

## 🎯 Step-by-Step Setup

### Step 1: Create Sample Data (30 seconds)
```batch
python 0_create_sample_data.py
```
✅ Creates 200 sample videos for testing

### Step 2: Extract Frames (20 seconds)
```batch
python 3_extract_frames_and_split.py
```
✅ Extracts 16 frames per video
✅ Splits into train/val/test

### Step 3: Train Model (15-30 minutes)
```batch
python 4_train_model_quick.py
```
✅ Trains 3D ResNet-18
✅ Saves best model automatically

### Step 4: Launch Web Interface (5 seconds)

**Choose ONE:**

#### Option A: Gradio (Recommended)
```batch
run_app.bat
```
Open: http://127.0.0.1:7860

#### Option B: Streamlit (Fastest)
```batch
run_streamlit.bat
```
Open: http://localhost:8501

#### Option C: REST API (For Developers)
```batch
run_api.bat
```
Open: http://localhost:5000

---

## 🎥 Using the Interface

1. **Upload Video**: Click "Choose a video file"
2. **Click Predict**: Get instant prediction
3. **View Results**: See confidence scores and probabilities

---

## 📂 Project Files

### Scripts
- `0_create_sample_data.py` - Generate test data
- `1_download_wlasl_dataset.py` - Download real WLASL dataset
- `2_preprocess_videos.py` - Clean and resize videos
- `3_extract_frames_and_split.py` - Extract frames
- `4_train_model_quick.py` - Quick training (CPU)
- `4_train_model.py` - Full training with visualizations

### Web Applications
- `app_gradio.py` - Gradio interface (all-in-one)
- `app_streamlit.py` - Streamlit interface (clean UI)
- `app_flask.py` - REST API (programmatic access)

### Batch Files
- `run_app.bat` - Launch Gradio
- `run_streamlit.bat` - Launch Streamlit
- `run_api.bat` - Launch Flask API

### Documentation
- `README.md` - Main documentation
- `WEB_INTERFACE_GUIDE.md` - Web interface guide
- `API_DOCUMENTATION.md` - REST API documentation
- `QUICK_START.md` - This file

---

## 🔧 Troubleshooting

### Issue: Model not found
**Solution:**
```batch
python 4_train_model_quick.py
```

### Issue: No videos found
**Solution:**
```batch
python 0_create_sample_data.py
python 3_extract_frames_and_split.py
```

### Issue: Import errors
**Solution:**
```batch
.venv\Scripts\activate
pip install -r requirements.txt
```

### Issue: Port already in use
**Solutions:**
- Gradio: Edit `app_gradio.py`, change `server_port=7860` to another port
- Streamlit: Run `streamlit run app_streamlit.py --server.port 8502`
- Flask: Edit `app_flask.py`, change `port=5000` to another port

---

## 📊 Expected Results

### With Sample Data:
- **Training Time**: 15-20 minutes (CPU)
- **Accuracy**: 70-90%
- **Use Case**: Testing and learning

### With Real WLASL Data:
- **Training Time**: 2-4 hours (CPU) / 30-60 min (GPU)
- **Accuracy**: 85-95%
- **Use Case**: Production deployment

---

## 🎯 Next Steps

### 1. Test with Your Own Videos
- Record ASL signs on your phone
- Upload to the web interface
- Get instant predictions!

### 2. Download Real Dataset
```batch
python 1_download_wlasl_dataset.py
```

### 3. Retrain with More Data
```batch
python 2_preprocess_videos.py
python 3_extract_frames_and_split.py
python 4_train_model.py
```

### 4. Deploy to Production
- Use Flask API for your app
- Export to ONNX for mobile
- Deploy to cloud (AWS, Azure, GCP)

---

## 💡 Tips for Best Results

### Recording Videos:
- ✅ Good lighting
- ✅ Clear hand visibility
- ✅ Stable camera
- ✅ Plain background
- ✅ 1-3 seconds long

### Training:
- ✅ More data = better accuracy
- ✅ Use GPU if available
- ✅ Monitor validation accuracy
- ✅ Save checkpoints

### Deployment:
- ✅ Use REST API for scalability
- ✅ Add authentication for security
- ✅ Implement rate limiting
- ✅ Cache predictions

---

## 📚 Learn More

- **Web Interfaces**: [WEB_INTERFACE_GUIDE.md](WEB_INTERFACE_GUIDE.md)
- **REST API**: [API_DOCUMENTATION.md](API_DOCUMENTATION.md)
- **Full Documentation**: [README.md](README.md)

---

## 🆘 Need Help?

### Common Questions:

**Q: How long does training take?**
A: 15-30 minutes on CPU, 5-10 minutes on GPU

**Q: Can I add more words?**
A: Yes! Add videos to `asl_dataset/raw_videos/new_word/`

**Q: How to improve accuracy?**
A: Use more training data and train longer

**Q: Can I use this commercially?**
A: Check WLASL dataset license first

---

## 🎉 You're Ready!

Start with the quick training and explore the web interfaces. Have fun recognizing ASL signs! 🤟

---

Made with ❤️ | ASL Word Recognition | 2025
