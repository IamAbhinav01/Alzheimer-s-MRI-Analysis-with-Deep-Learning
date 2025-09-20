# 🧠 Alzheimer's MRI Analysis

A deep learning application for analyzing MRI brain scans to predict Alzheimer's disease stages using computer vision and explainable AI techniques.

## 📋 Overview

This project implements a convolutional neural network (CNN) based on ResNet-18 architecture to classify MRI brain images into four categories of cognitive impairment:

- **No Impairment** - Healthy brain
- **Very Mild Impairment** - Early stage cognitive decline
- **Mild Impairment** - Moderate cognitive decline
- **Moderate Impairment** - Advanced cognitive decline

The application includes a Streamlit web interface for interactive analysis and Grad-CAM visualization to provide interpretable insights into the model's decision-making process.

## 🚀 Features

- **Deep Learning Classification**: ResNet-18 based CNN for MRI image classification
- **Interactive Web Interface**: Streamlit-based UI for easy image upload and analysis
- **Explainable AI**: Grad-CAM visualization to highlight important brain regions
- **Confidence Scoring**: Detailed probability scores for each classification category
- **Image Processing**: Automatic preprocessing and normalization of MRI images
- **Download Functionality**: Export Grad-CAM overlay images for further analysis

## 🛠️ Installation

### Prerequisites

- Python 3.10 or higher
- CUDA-compatible GPU (recommended for training)

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Alzemier_Analysis
   ```

2. **Create and activate virtual environment**
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   # Or using uv (if available)
   uv sync
   ```

## 📁 Project Structure

```
Alzemier_Analysis/
├── 📄 main.py                    # Streamlit web application
├── 📄 alzheimer.ipynb           # Model training notebook
├── 📄 model_evaluvation.ipynb   # Model evaluation notebook
├── 📄 gpu_test.ipynb           # GPU testing utilities
├── 🧠 Alzehimer.pth            # Trained model weights
├── 📊 pyproject.toml           # Project dependencies
├── 📁 alzheimer/               # Dataset directory
│   └── Combined Dataset/
│       ├── train/              # Training images
│       └── test/              # Testing images
└── 📁 venv/                   # Virtual environment
```

## 🎯 Usage

### Running the Web Application

1. **Start the Streamlit app**
   ```bash
   streamlit run main.py
   ```

2. **Open your browser** and navigate to `http://localhost:8501`

3. **Upload an MRI image** using the file uploader

4. **View results** including:
   - Classification prediction
   - Confidence scores
   - Grad-CAM heatmap visualization
   - Original image comparison

### Training the Model

1. **Open the training notebook**
   ```bash
   jupyter notebook alzheimer.ipynb
   ```

2. **Follow the notebook cells** to:
   - Load and preprocess the dataset
   - Train the ResNet-18 model
   - Evaluate model performance
   - Save trained weights

## 🔬 Technical Details

### Model Architecture

- **Base Model**: ResNet-18 (pretrained on ImageNet)
- **Input Size**: 224×224×3 RGB images
- **Output**: 4-class classification
- **Optimizer**: Adam optimizer
- **Loss Function**: Cross-entropy loss

### Data Preprocessing

```python
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])
```

### Grad-CAM Implementation

The application includes a custom Grad-CAM implementation to visualize which regions of the brain the model focuses on when making predictions:

- **Target Layer**: ResNet-18's final convolutional layer
- **Visualization**: Heatmap overlay on original MRI images
- **Export**: Downloadable PNG images with Grad-CAM overlays

## 📊 Dataset

The project uses a combined dataset with the following structure:

- **Training Set**: 10,240 images (2,560 per class)
- **Test Set**: 1,287 images (distributed across classes)
- **Image Format**: JPG files
- **Classes**: 4 cognitive impairment levels

## ⚠️ Important Disclaimers

- **Research Purpose Only**: This project is intended for research and educational purposes
- **Not for Clinical Use**: Do not use this tool for actual medical diagnosis
- **Consult Healthcare Professionals**: Always consult qualified medical professionals for health-related decisions
- **Data Privacy**: Ensure compliance with medical data privacy regulations when handling MRI images

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

### Development Setup

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Dataset contributors and researchers in the Alzheimer's disease field
- PyTorch and Torchvision teams for the deep learning framework
- Streamlit team for the web application framework
- OpenCV community for computer vision utilities

## 📞 Contact

For questions or support, please open an issue in the repository or contact the maintainers.

---

**Remember**: This is a research project. Always consult healthcare professionals for medical advice and diagnosis.
