# Hand Gesture Recognition System

**SkillCraft Technology - ML Internship Task 4**

## 📋 Project Information

- **Intern**: Mayank Chaudhary
- **Intern ID**: SCT/AUG25/5568
- **Email**: chaudharymayank8928@gmail.com
- **LinkedIn**: https://www.linkedin.com/in/-mayank-chaudhary
- **Company**: SkillCraft Technology
- **Repository**: SCT_ML_4
- **Task**: ML Internship Task 4

## 🎯 Project Overview

This project implements a comprehensive hand gesture recognition system that can accurately identify and classify different hand gestures from image or video data, enabling intuitive human-computer interaction and gesture-based control systems. The system uses deep learning techniques with Convolutional Neural Networks (CNNs) to process infrared images from the LeapGestRecog dataset.

## 🗂️ Dataset Information

### About the LeapGestRecog Dataset

The Hand Gesture Recognition database consists of near infrared images acquired by the Leap Motion sensor. The dataset contains:

- **10 different subjects** (5 men and 5 women)
- **10 distinct hand gestures**:
  1. **01_palm** - Open palm gesture
  2. **02_l** - L-shaped gesture
  3. **03_fist** - Closed fist
  4. **04_fist_moved** - Moving fist gesture
  5. **05_thumb** - Thumbs up gesture
  6. **06_index** - Index finger pointing
  7. **07_ok** - OK sign gesture
  8. **08_palm_moved** - Moving palm gesture
  9. **09_c** - C-shaped gesture
  10. **10_down** - Thumbs down gesture

### Dataset Structure

```
leapGestRecog/
├── 00/                    # Subject 00
│   ├── 01_palm/          # Palm gesture images
│   ├── 02_l/             # L gesture images
│   ├── ...               # Other gesture folders
│   └── 10_down/          # Down gesture images
├── 01/                    # Subject 01
├── ...                    # Other subjects
└── 09/                    # Subject 09
```

Each gesture folder contains approximately 200 infrared PNG images with naming convention: `frame_{subject_id}_{gesture_id}_{frame_number}.png`

## 🏗️ System Architecture

### Core Components

1. **Data Preprocessing Pipeline** (`data_preprocessing.py`)
   - Dataset loading and organization
   - Image preprocessing and normalization
   - Train/validation/test splitting (subject-independent and random)
   - Data visualization and analysis

2. **Model Architectures** (`gesture_model.py`)
   - Multiple CNN architectures (Small, Medium, Large)
   - EfficientNet-inspired model
   - Attention mechanisms for improved focus
   - Residual blocks for deeper networks

3. **Training System** (`train_gesture_model.py`)
   - Comprehensive training pipeline
   - Early stopping and learning rate scheduling
   - Model checkpointing and validation
   - Performance visualization and metrics

4. **Inference System** (`inference.py`)
   - Real-time webcam gesture recognition
   - Single image and video file processing
   - Batch processing for multiple images
   - Performance monitoring and visualization

## 🚀 Features

### Advanced Machine Learning Features

- **Multiple Model Architectures**: Choose from lightweight to high-performance models
- **Attention Mechanisms**: Improved spatial attention for better gesture focus
- **Data Augmentation**: Comprehensive augmentation for better generalization
- **Subject-Independent Evaluation**: More realistic evaluation methodology
- **Early Stopping**: Prevents overfitting with patience-based stopping
- **Learning Rate Scheduling**: Adaptive learning rate adjustment

### Real-Time Inference Capabilities

- **Webcam Integration**: Real-time gesture recognition from camera feed
- **Confidence Thresholding**: Adjustable confidence levels for predictions
- **Performance Monitoring**: FPS and inference time tracking
- **Batch Processing**: Efficient processing of multiple images/videos
- **Visual Feedback**: Overlay predictions on video frames

### Comprehensive Evaluation

- **Multiple Metrics**: Accuracy, precision, recall, F1-score
- **Confusion Matrix**: Detailed class-wise performance analysis
- **Performance Visualization**: Training curves and model analysis
- **Cross-Subject Validation**: Subject-independent performance evaluation

## 📦 Installation

### Prerequisites

- Python 3.8 or higher
- Jupyter Notebook or JupyterLab
- CUDA-compatible GPU (optional, for faster training)

### Setup Instructions

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd SCT_ML_4
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv gesture_env
   
   # On Windows
   gesture_env\Scripts\activate
   
   # On macOS/Linux
   source gesture_env/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install jupyter  # If not already installed
   ```

4. **Start Jupyter Notebook**:
   ```bash
   jupyter notebook
   ```

5. **Open the notebook**:
   Open `Hand_Gesture_Recognition.ipynb` in Jupyter

## 🎮 Usage

### **Single Jupyter Notebook - Complete Solution**

The entire project is now contained in one comprehensive Jupyter notebook: `Hand_Gesture_Recognition.ipynb`

### **How to Use:**

1. **Open the notebook**:
   ```bash
   jupyter notebook Hand_Gesture_Recognition.ipynb
   ```

2. **Run all cells sequentially** for the complete pipeline:
   - 📊 **Data Loading and Analysis** - Dataset visualization and preprocessing
   - 🏗️ **Model Architecture** - CNN model definitions and configurations  
   - 🎯 **Training Pipeline** - Complete training with evaluation metrics
   - 📈 **Model Evaluation** - Performance analysis and visualizations
   - 🔮 **Real-Time Inference** - Webcam integration and testing

3. **Customize the configuration** in the training section:
   ```python
   config = {
       'model_type': 'medium',  # 'small', 'medium', 'large'
       'batch_size': 32,
       'epochs': 20,
       'learning_rate': 0.001,
       # ... other parameters
   }
   ```

4. **Start real-time webcam recognition**:
   ```python
   inference_system.predict_webcam()
   ```

### **Key Features Available in the Notebook:**

- **Interactive Training** with progress bars and real-time metrics
- **Dataset Visualization** with sample images and statistics
- **Model Comparison** between different architectures
- **Performance Analysis** with confusion matrices and classification reports
- **Real-time Inference** with webcam integration
- **Sample Predictions** with confidence scores and visualizations

### 4. Advanced Usage Examples

#### Custom Training Configuration
```python
from data_preprocessing import LeapGestureDataLoader
from gesture_model import GestureRecognitionCNN, create_data_loaders
from train_gesture_model import GestureTrainer

# Load data
data_loader = LeapGestureDataLoader('leapGestRecog')
splits = data_loader.create_train_val_test_split(subject_independent=True)

# Create model
model = GestureRecognitionCNN(num_classes=10, model_size='medium', use_attention=True)

# Train with custom parameters
trainer = GestureTrainer(model)
results = trainer.train(
    train_loader, val_loader,
    epochs=50, learning_rate=0.001,
    patience=10
)
```

#### Custom Inference
```python
from inference import GestureInference

# Initialize inference system
inference = GestureInference('path/to/model.pth', confidence_threshold=0.7)

# Predict from image
result = inference.predict_single(image_array)
print(f"Predicted gesture: {result['predicted_gesture']}")
print(f"Confidence: {result['confidence']:.3f}")
```

## 📊 Model Performance

### Expected Performance Metrics

Based on the comprehensive evaluation methodology:

- **Subject-Independent Accuracy**: 85-95%
- **Random Split Accuracy**: 90-98%
- **Inference Speed**: 
  - CPU: ~20-50 FPS
  - GPU: ~100-200 FPS

### Model Comparison

| Model Type | Parameters | Accuracy | Speed (FPS) | Memory Usage |
|------------|------------|----------|-------------|--------------|
| Small CNN  | ~1M        | 85-90%   | 100+        | Low          |
| Medium CNN | ~3M        | 90-95%   | 50-100      | Medium       |
| Large CNN  | ~10M       | 92-97%   | 20-50       | High         |
| EfficientNet| ~5M       | 93-98%   | 30-80       | Medium       |

## 🔧 Configuration Options

### Model Configuration
```python
# Available model sizes and configurations
model_configs = {
    'small': {'size': 'small', 'params': '~1M', 'use_case': 'Real-time applications'},
    'medium': {'size': 'medium', 'params': '~3M', 'use_case': 'Balanced performance'},
    'large': {'size': 'large', 'params': '~10M', 'use_case': 'Maximum accuracy'},
    'efficient': {'type': 'EfficientNet', 'params': '~5M', 'use_case': 'Mobile deployment'}
}
```

### Training Configuration
```python
training_config = {
    'batch_size': 32,           # Batch size for training
    'learning_rate': 0.001,     # Initial learning rate
    'epochs': 100,              # Maximum training epochs
    'patience': 15,             # Early stopping patience
    'weight_decay': 1e-4,       # L2 regularization
    'use_augmentation': True,   # Data augmentation
    'scheduler': 'plateau'      # Learning rate scheduler
}
```

## 📈 Monitoring and Visualization

The system provides comprehensive monitoring and visualization:

### Training Monitoring
- Real-time loss and accuracy tracking
- Learning rate scheduling visualization
- Early stopping monitoring
- Validation performance tracking

### Inference Monitoring
- Real-time FPS calculation
- Inference time measurement
- Confidence level visualization
- Top-k predictions display

### Performance Analysis
- Confusion matrix generation
- Per-class performance metrics
- Training history visualization
- Model comparison charts

## 🔍 Troubleshooting

### Common Issues and Solutions

1. **CUDA Out of Memory**
   ```bash
   # Reduce batch size in training configuration
   # Use smaller model architecture
   # Enable gradient checkpointing
   ```

2. **Low FPS in Real-time Inference**
   ```bash
   # Use smaller model (small or medium)
   # Reduce input image resolution
   # Use GPU acceleration
   # Optimize OpenCV build
   ```

3. **Poor Model Performance**
   ```bash
   # Increase training epochs
   # Adjust learning rate
   # Use data augmentation
   # Try different model architectures
   ```

4. **Camera Access Issues**
   ```bash
   # Check camera permissions
   # Try different camera_id values (0, 1, 2...)
   # Verify OpenCV camera support
   ```

## 📁 Project Structure

```
SCT_ML_4/
├── leapGestRecog/                 # Dataset directory
│   ├── 00/                        # Subject folders
│   ├── 01/
│   └── ...
├── Hand_Gesture_Recognition.ipynb # 🎯 MAIN NOTEBOOK - Complete Solution
├── requirements.txt               # Dependencies
└── README.md                     # This file
```

### **Simplified Structure Benefits:**

✅ **Single File Solution** - Everything in one comprehensive notebook  
✅ **Easy to Follow** - Sequential execution from start to finish  
✅ **Interactive Development** - Real-time feedback and visualization  
✅ **Complete Documentation** - Detailed explanations and markdown cells  
✅ **Reproducible Results** - Run all cells for consistent outcomes  

## 🤝 Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch
3. Implement your changes with proper documentation
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is developed as part of the SkillCraft Technology ML Internship program.


## 🙏 Acknowledgments

- **SkillCraft Technology** for providing the internship opportunity
- **LeapGestRecog Dataset** creators for the comprehensive gesture dataset
- **PyTorch Community** for the excellent deep learning framework
- **OpenCV Team** for computer vision capabilities

## 📚 References

1. Hand Gesture Recognition using Deep Learning
2. Convolutional Neural Networks for Image Classification
3. Real-time Computer Vision Applications
4. LeapMotion Sensor Technology
5. Attention Mechanisms in Computer Vision

---

*This project demonstrates the implementation of a state-of-the-art hand gesture recognition system using modern deep learning techniques and computer vision methodologies.* 