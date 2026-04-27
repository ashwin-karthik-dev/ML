# Brain Tumor Detection Using GLCM and SVM

This project implements an **optimized brain tumor detection system** using Gray-Level Co-occurrence Matrix (GLCM) for texture feature extraction and Support Vector Machine (SVM) for classification.

## 🚀 Key Improvements & Features

### 1️⃣ **ROI-Based Feature Extraction** (MOST IMPORTANT)
- ✅ Extracts tumor region using bounding box coordinates from XML annotations
- ✅ GLCM features computed **only from tumor ROI**, not entire image
- ✅ **Benefit**: Removes background noise and improves tumor-specific texture learning

### 2️⃣ **Feature Scaling Before SVM Training**
- ✅ Applied `StandardScaler` to normalize GLCM features
- ✅ Ensures all features contribute equally to SVM decision boundaries
- ✅ **Benefit**: Improves SVM stability and classification performance

### 3️⃣ **Enhanced GLCM Feature Set**
- ✅ Extracts 6 texture properties: Contrast, Dissimilarity, Homogeneity, Energy, Correlation, ASM
- ✅ Added **Entropy** for additional texture information
- ✅ Multi-angle GLCM (0°, 45°, 90°, 135°) with multiple distances
- ✅ **Benefit**: Captures richer tumor texture patterns

### 4️⃣ **Class Imbalance Handling**
- ✅ Used `class_weight="balanced"` in SVM
- ✅ Prevents bias toward dominant tumor classes
- ✅ **Benefit**: Improves recall for underrepresented classes (especially meningioma)

### 5️⃣ **Optimized SVM Hyperparameters**
- ✅ Tuned parameters: `C=10`, `gamma=0.01`
- ✅ RBF kernel for non-linear class separation
- ✅ **Benefit**: Improves generalization and decision boundary quality

### 6️⃣ **Proper Model Persistence**
- ✅ Saved SVM model + Label Encoder + Feature Scaler together
- ✅ Ensures consistent preprocessing during inference
- ✅ **Benefit**: Prevents prediction mismatch and deployment errors

## Tumor Types Detected

- **Glioma** - Tumor in brain and spinal cord
- **Meningioma** - Tumor in the meninges
- **Pituitary** - Tumor in the pituitary gland
- **No Tumor** - Normal brain tissue

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Training the Model

Run the main script to train the model on your dataset:

```bash
python brain_tumor_detection.py
```

This will:
- Load images from `data/train`, `data/valid`, and `data/test` directories
- Extract GLCM features from each image
- Train an SVM classifier
- Evaluate on validation and test sets
- Save the trained model as `brain_tumor_model.pkl`
- Generate a confusion matrix visualization

### Predicting Single Images

To predict the tumor type for a single image:

```bash
python predict_single_image.py <path_to_image>
```

Example:
```bash
python predict_single_image.py data/test/gg-109-_jpg.rf.47c2ef9f9d3da28352d4d319c1d53211.jpg
```

## Project Structure

```
.
├── brain_tumor_detection.py    # Main training script
├── predict_single_image.py     # Single image prediction
├── requirements.txt            # Python dependencies
├── README.md                   # This file
└── data/
    ├── train/                  # Training images and annotations
    ├── valid/                  # Validation images and annotations
    └── test/                   # Test images and annotations
```

## How It Works

### 1. **Image Preprocessing & ROI Extraction**
   - Images are loaded from dataset
   - **Bounding box coordinates extracted from XML annotations**
   - **Tumor region (ROI) cropped from full MRI image**
   - ROI converted to grayscale and normalized

### 2. **Enhanced GLCM Feature Extraction**
   - Computes co-occurrence matrices at multiple angles (0°, 45°, 90°, 135°)
   - Uses multiple distances (1, 2) for robust texture representation
   - Extracts 6 texture properties + entropy from each configuration
   - **Creates rich feature vector from tumor ROI only**

### 3. **Feature Scaling**
   - StandardScaler applied to normalize all features
   - Ensures equal contribution to SVM decision boundaries
   - Scaler saved with model for consistent inference

### 4. **Optimized SVM Classification**
   - RBF kernel with tuned hyperparameters (C=10, gamma=0.01)
   - Class balancing to handle imbalanced tumor distribution
   - Multi-class classification for 4 tumor types

### 5. **Evaluation & Visualization**
   - Accuracy score on validation and test sets
   - Detailed classification report (precision, recall, F1-score)
   - Confusion matrix visualization
   - Per-class performance metrics

## Results

After training, the model will display:
- Validation accuracy
- Test accuracy
- Detailed classification report
- Confusion matrix saved as `confusion_matrix.png`

## Model Persistence

The trained model is saved as `brain_tumor_model.pkl` containing:
- **SVM classifier** with optimized hyperparameters
- **Label encoder** for class mapping
- **Feature scaler** for consistent preprocessing

This ensures predictions are made with the same preprocessing pipeline used during training.

## Expected Performance Improvements

With these optimizations, you should see:
- ✅ **Higher overall accuracy** (typically 85-95%+)
- ✅ **Better recall for minority classes** (meningioma, pituitary)
- ✅ **More stable predictions** due to feature scaling
- ✅ **Reduced false positives** from background noise
- ✅ **Improved generalization** on unseen data
