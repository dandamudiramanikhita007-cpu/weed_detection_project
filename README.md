# 🌿 Weed Detection Using Images

A college project that detects weeds in agricultural field images using YOLO deep learning, OpenCV, and Streamlit.

## 📋 Project Overview

This application allows users to upload photos of agricultural fields, detects weeds using a trained YOLOv8 model, highlights detected weeds with bounding boxes, and displays detection statistics.

## 🛠️ Technologies Used

- **Python 3.8+** - Programming language
- **Streamlit** - Web application framework
- **YOLOv8 (ultralytics)** - Deep learning object detection model
- **OpenCV** - Image processing and bounding box drawing
- **Pillow (PIL)** - Image handling
- **NumPy** - Numerical operations
- **Pandas** - Data display

All tools are **free and open-source**. No paid APIs are used.

## 📁 Project Structure

```
Weed_Detection_Project/
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── .gitignore                  # Git ignore file
│
├── models/                     # Trained YOLO model files (create after training)
│   └── best.pt                 # Trained model weights
│
├── dataset/                    # Training/validation dataset (prepare your own)
│   ├── data.yaml               # Dataset configuration
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── val/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
│
├── sample_images/              # Sample images for testing (add your own)
│   └── field1.jpg
│
├── utils/                      # Helper modules
│   ├── __init__.py
│   ├── model_loader.py         # Load YOLO model
│   └── detector.py             # Run detection and draw boxes
│
└── notebooks/                  # Jupyter notebooks for training
    └── train_model.ipynb       # Model training notebook
```

## 🚀 Getting Started

### 1. Clone or Download the Project

Download all files to a folder on your computer.

### 2. Install Dependencies

Open a terminal/command prompt in the project folder and run:

```bash
pip install -r requirements.txt
```

### 3. Prepare the Dataset

You need a labeled dataset of weed images for training. Free options include:

- **DeepWeeds Dataset** - 17,509 images of 8 weed species (free)
- **Weed25 Dataset** - 25 weed species images (research)
- **Kaggle Weed Detection Datasets** - Multiple free options

Organize your dataset in YOLO format:
```
dataset/
├── data.yaml
├── train/images/  and  train/labels/
├── val/images/    and  val/labels/
└── test/images/   and  test/labels/
```

Label files should be in YOLO format: `class_id x_center y_center width height` (normalized 0-1)

### 4. Train the Model

Use the `notebooks/train_model.ipynb` Jupyter notebook to train a YOLOv8 model on your dataset. Save the trained model as:

```
models/best.pt
```

### 5. Run the Application

```bash
streamlit run app.py
```

The app will open in your web browser at `http://localhost:8501`.

## 📖 How to Use

1. **Upload Image**: Click "Browse files" and select a field image (JPG, JPEG, or PNG)
2. **Adjust Settings**: Use the sidebar to set model path and confidence threshold
3. **View Results**: The app displays the original image and detected weeds with bounding boxes
4. **Check Statistics**: View total weeds detected, average confidence, and highest confidence
5. **Download**: Click "Download Processed Image" to save the result

## ⚠️ Important Notes

- **No pre-trained model included**: You must train your own YOLO model on weed data. The app will show a warning if `models/best.pt` is not found.
- **No random dataset downloaded**: You need to provide your own weed detection dataset.
- **Confidence threshold**: Lower values detect more weeds but may include false positives. Higher values are more strict.

## 🎓 College Project Submission

This project is suitable for:
- Computer Vision course
- Machine Learning course
- Final year college project
- Mini project for CSE/IT/ECE branches

### Suggested Project Report Sections

1. Introduction
2. Literature Survey
3. System Requirements
4. Methodology (YOLO algorithm explanation)
5. Dataset Description
6. Model Training
7. Implementation (Streamlit app)
8. Results and Screenshots
9. Conclusion
10. Future Scope

## 🤝 Contributing

This is a student project. Feel free to modify and improve it.

## 📄 License

Free for educational and personal use.

---

**Built with ❤️ for learning Computer Vision**