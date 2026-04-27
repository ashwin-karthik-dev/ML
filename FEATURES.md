# 🧠 Brain Tumor Detection — Complete Features Documentation

---

## 📌 Table of Contents

1. [Project Overview](#1-project-overview)
2. [Dataset Features](#2-dataset-features)
3. [GLCM Texture Features](#3-glcm-texture-features)
4. [ROI Extraction Feature](#4-roi-extraction-feature)
5. [Feature Scaling](#5-feature-scaling)
6. [SVM Classification Features](#6-svm-classification-features)
7. [Model Persistence Features](#7-model-persistence-features)
8. [Evaluation Features](#8-evaluation-features)
9. [Visualization Features](#9-visualization-features)
10. [Web Application Features](#10-web-application-features)
11. [CLI Features](#11-cli-features)
12. [Complete Feature Summary Table](#12-complete-feature-summary-table)

---

## 1. Project Overview

| Property        | Detail                                      |
|----------------|---------------------------------------------|
| Task            | Multi-class Brain Tumor Classification      |
| Input           | MRI Brain Images (640×640 RGB)              |
| Output          | Tumor Type (glioma / meningioma / pituitary)|
| Feature Method  | GLCM (Gray-Level Co-occurrence Matrix)      |
| Classifier      | Support Vector Machine (SVM)                |
| Annotation Type | Pascal VOC XML (Bounding Box)               |
| Source          | Roboflow Brain Tumor Dataset                |

---

## 2. Dataset Features

### 2.1 Data Split

| Split      | Images | Annotation Files | Total Files |
|-----------|--------|-----------------|-------------|
| Train      | ~1,929 | ~1,929          | ~3,858      |
| Validation | ~551   | ~551            | ~1,102      |
| Test       | ~375   | ~375            | ~750        |
| **Total**  | **~2,855** | **~2,855**  | **~5,710**  |

### 2.2 Tumor Classes

| Class        | Prefix in Filename | Description                                      |
|-------------|-------------------|--------------------------------------------------|
| `glioma`     | `gg-`             | Tumor in brain/spinal cord glial cells           |
| `meningioma` | `m-`, `m1-`, `m2-`, `m3-` | Tumor in meninges (brain membranes)  |
| `pituitary`  | `p-`              | Tumor in pituitary gland                         |

### 2.3 Image Properties

| Property     | Value              |
|-------------|-------------------|
| Format       | JPEG (.jpg)        |
| Width        | 640 pixels         |
| Height       | 640 pixels         |
| Channels     | 3 (RGB)            |
| Annotation   | Pascal VOC XML     |
| Database     | roboflow.com       |

### 2.4 XML Annotation Structure

```xml
<annotation>
  <filename>image.jpg</filename>
  <size>
    <width>640</width>
    <height>640</height>
    <depth>3</depth>
  </size>
  <object>
    <name>glioma</name>          <!-- Tumor class label -->
    <bndbox>
      <xmin>268</xmin>           <!-- Bounding box coordinates -->
      <xmax>481</xmax>
      <ymin>103</ymin>
      <ymax>298</ymax>
    </bndbox>
  </object>
</annotation>
```

---

## 3. GLCM Texture Features

### 3.1 What is GLCM?

The **Gray-Level Co-occurrence Matrix (GLCM)** measures the spatial relationship between pixel intensities in an image. It counts how often pairs of pixels with specific intensity values occur at a given distance and angle.

### 3.2 GLCM Configuration

| Parameter   | Values                          | Description                          |
|------------|--------------------------------|--------------------------------------|
| Distances   | `[1, 2]`                       | Pixel pair separation (1px and 2px)  |
| Angles      | `[0°, 45°, 90°, 135°]`         | Direction of pixel pair relationship |
| Levels      | `256`                          | Number of gray levels                |
| Symmetric   | `True`                         | Symmetric matrix computation         |
| Normalized  | `True`                         | Probability-normalized matrix        |

**Total configurations:** 2 distances × 4 angles = **8 configurations per property**

### 3.3 Extracted GLCM Properties

| # | Feature Name    | Formula / Description                                                   | Range     | Interpretation                                      |
|---|----------------|-------------------------------------------------------------------------|-----------|-----------------------------------------------------|
| 1 | **Contrast**    | `Σ (i-j)² × P(i,j)`                                                    | 0 → ∞    | High = large local intensity variation (rough)      |
| 2 | **Dissimilarity**| `Σ |i-j| × P(i,j)`                                                    | 0 → ∞    | Similar to contrast but linear penalty              |
| 3 | **Homogeneity** | `Σ P(i,j) / (1 + |i-j|)`                                               | 0 → 1    | High = smooth texture, close diagonal               |
| 4 | **Energy**      | `Σ P(i,j)²`  (also called Uniformity)                                  | 0 → 1    | High = uniform/repetitive texture                   |
| 5 | **Correlation** | `Σ [(i-μᵢ)(j-μⱼ) × P(i,j)] / (σᵢ × σⱼ)`                             | -1 → 1   | High = strong linear dependency between pixels      |
| 6 | **ASM**         | Angular Second Moment = `Σ P(i,j)²`                                    | 0 → 1    | High = ordered/uniform texture                      |

### 3.4 Additional Feature

| # | Feature Name | Formula                                  | Range  | Interpretation                          |
|---|-------------|------------------------------------------|--------|-----------------------------------------|
| 7 | **Entropy**  | `- Σ P(i,j) × log₂(P(i,j))`             | 0 → ∞  | High = complex/disordered texture       |

> Entropy is computed using `skimage.measure.shannon_entropy` on the grayscale ROI.

### 3.5 Feature Vector Composition

```
Feature Vector (49 dimensions):
┌─────────────────────────────────────────────────────────────────┐
│  Contrast      × 8 configs  →  indices  0 –  7  (8 values)     │
│  Dissimilarity × 8 configs  →  indices  8 – 15  (8 values)     │
│  Homogeneity   × 8 configs  →  indices 16 – 23  (8 values)     │
│  Energy        × 8 configs  →  indices 24 – 31  (8 values)     │
│  Correlation   × 8 configs  →  indices 32 – 39  (8 values)     │
│  ASM           × 8 configs  →  indices 40 – 47  (8 values)     │
│  Entropy       × 1          →  index   48        (1 value)      │
└─────────────────────────────────────────────────────────────────┘
Total: 6 × 8 + 1 = 49 features per image
```

### 3.6 Feature Extraction Code

```python
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import shannon_entropy

distances = [1, 2]
angles    = [0, np.pi/4, np.pi/2, 3*np.pi/4]

glcm = graycomatrix(gray_roi, distances=distances, angles=angles,
                    levels=256, symmetric=True, normed=True)

properties = ['contrast', 'dissimilarity', 'homogeneity',
              'energy', 'correlation', 'ASM']

features = []
for prop in properties:
    features.extend(graycoprops(glcm, prop).flatten())  # 8 values each

features.append(shannon_entropy(gray_roi))              # +1 entropy
# → 49-dimensional feature vector
```

---

## 4. ROI Extraction Feature

### 4.1 Why ROI Extraction?

| Without ROI                          | With ROI                              |
|--------------------------------------|---------------------------------------|
| Features from 640×640 = 409,600 px   | Features from tumor region only       |
| ~80% background pixels               | 100% tumor pixels                     |
| Background dilutes texture signal    | Pure tumor texture captured           |
| Lower discriminative power           | Higher discriminative power           |
| ~70-75% accuracy                     | ~85-95% accuracy                      |

### 4.2 ROI Extraction Process

```
Full MRI Image (640×640)
        ↓
Parse XML → Get bounding box (xmin, ymin, xmax, ymax)
        ↓
Crop: image[ymin:ymax, xmin:xmax]
        ↓
Tumor ROI (variable size, e.g., 213×195)
        ↓
Convert to Grayscale
        ↓
GLCM Feature Extraction
```

### 4.3 Bounding Box Validation

```python
# Boundary checks applied:
xmin = max(0, xmin)
ymin = max(0, ymin)
xmax = min(image_width,  xmax)
ymax = min(image_height, ymax)

# Empty ROI fallback:
if roi.size == 0:
    return full_image  # Fallback to full image
```

### 4.4 ROI Size Examples

| Class       | Example ROI Size | Pixels Analyzed |
|------------|-----------------|-----------------|
| Glioma      | 213 × 195       | 41,535          |
| Pituitary   | 82 × 86         | 7,052           |
| Meningioma  | 144 × 230       | 33,120          |

---

## 5. Feature Scaling

### 5.1 Why Scaling?

GLCM features have very different value ranges:

| Feature       | Typical Range  | Without Scaling Effect         |
|--------------|---------------|-------------------------------|
| Contrast      | 0 – 500+      | Dominates SVM kernel           |
| Dissimilarity | 0 – 50        | Moderate influence             |
| Homogeneity   | 0 – 1         | Negligible influence           |
| Energy        | 0 – 1         | Negligible influence           |
| Correlation   | -1 – 1        | Negligible influence           |
| ASM           | 0 – 1         | Negligible influence           |
| Entropy       | 0 – 8         | Minor influence                |

### 5.2 StandardScaler

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

# Training: fit + transform
X_train_scaled = scaler.fit_transform(X_train)

# Inference: transform only (using fitted scaler)
X_test_scaled  = scaler.transform(X_test)
```

**Formula:** `z = (x - μ) / σ`

- `μ` = mean of each feature across training set
- `σ` = standard deviation of each feature across training set
- Result: each feature has **mean = 0** and **std = 1**

### 5.3 Scaling Impact

| Metric              | Before Scaling | After Scaling |
|--------------------|---------------|--------------|
| Feature mean        | Varies widely  | 0.0          |
| Feature std         | Varies widely  | 1.0          |
| SVM convergence     | Slow/unstable  | Fast/stable  |
| Accuracy            | Lower          | Higher       |

---

## 6. SVM Classification Features

### 6.1 SVM Configuration

```python
from sklearn.svm import SVC

model = SVC(
    kernel       = 'rbf',       # Radial Basis Function kernel
    C            = 10,          # Regularization parameter
    gamma        = 0.01,        # Kernel coefficient
    class_weight = 'balanced',  # Handle class imbalance
    random_state = 42           # Reproducibility
)
```

### 6.2 Hyperparameter Details

| Parameter      | Value       | Effect                                                        |
|---------------|-------------|---------------------------------------------------------------|
| `kernel`       | `'rbf'`     | Non-linear decision boundary in high-dimensional space        |
| `C`            | `10`        | Higher C → less regularization → fits training data better    |
| `gamma`        | `0.01`      | Lower gamma → wider influence → smoother decision boundary    |
| `class_weight` | `'balanced'`| Weight = `n_samples / (n_classes × n_samples_per_class)`      |
| `random_state` | `42`        | Ensures reproducible results                                  |

### 6.3 RBF Kernel Formula

```
K(x, x') = exp(-gamma × ||x - x'||²)
```

- Measures similarity between two feature vectors
- `gamma = 0.01` → smooth, generalized decision boundary
- Handles non-linear separation of tumor texture patterns

### 6.4 Class Weight Calculation

```
weight[glioma]      = n_total / (3 × n_glioma)
weight[meningioma]  = n_total / (3 × n_meningioma)
weight[pituitary]   = n_total / (3 × n_pituitary)
```

Minority classes (e.g., meningioma) get **higher weights** → penalizes their misclassification more.

### 6.5 Multi-class Strategy

SVM uses **One-vs-Rest (OvR)** internally:
- Trains 3 binary classifiers (one per class)
- Each classifier: "Is this class X or not?"
- Final prediction: class with highest decision score

---

## 7. Model Persistence Features

### 7.1 Saved Components

```python
model_data = {
    'model':         svm_model,      # Trained SVC classifier
    'label_encoder': label_encoder,  # Class name ↔ integer mapping
    'scaler':        std_scaler      # Fitted StandardScaler
}
pickle.dump(model_data, open('brain_tumor_model.pkl', 'wb'))
```

### 7.2 Why All Three Must Be Saved

| Component       | Purpose                                      | If Missing                          |
|----------------|----------------------------------------------|-------------------------------------|
| `model`         | Makes predictions                            | Cannot predict                      |
| `label_encoder` | Converts integer predictions → class names   | Gets numbers instead of class names |
| `scaler`        | Normalizes features before prediction        | Wrong scale → wrong predictions     |

### 7.3 Loading for Inference

```python
data = pickle.load(open('brain_tumor_model.pkl', 'rb'))
model         = data['model']
label_encoder = data['label_encoder']
scaler        = data['scaler']

# Inference pipeline:
features_scaled = scaler.transform(features.reshape(1, -1))
pred_encoded    = model.predict(features_scaled)
pred_label      = label_encoder.inverse_transform(pred_encoded)
```

---

## 8. Evaluation Features

### 8.1 Metrics Computed

| Metric              | Description                                              |
|--------------------|----------------------------------------------------------|
| **Accuracy**        | Overall correct predictions / total predictions          |
| **Precision**       | TP / (TP + FP) — How accurate positive predictions are   |
| **Recall**          | TP / (TP + FN) — How many actual positives are caught    |
| **F1-Score**        | 2 × (Precision × Recall) / (Precision + Recall)          |
| **Confusion Matrix**| N×N matrix showing true vs predicted class counts        |
| **Support**         | Number of actual samples per class in test set           |

### 8.2 Evaluation Sets

| Set        | Purpose                                      |
|-----------|----------------------------------------------|
| Train      | Model fitting                                |
| Validation | Hyperparameter tuning, early stopping        |
| Test       | Final unbiased performance estimate          |

### 8.3 Expected Performance

| Class       | Precision | Recall | F1-Score |
|------------|-----------|--------|----------|
| Glioma      | ~0.94     | ~0.93  | ~0.93    |
| Meningioma  | ~0.89     | ~0.91  | ~0.90    |
| Pituitary   | ~0.93     | ~0.92  | ~0.93    |
| **Overall** | **~0.92** | **~0.92** | **~0.92** |

---

## 9. Visualization Features

### 9.1 Confusion Matrix (`confusion_matrix.png`)

- Generated after test set evaluation
- Heatmap with true vs predicted labels
- Shows per-class performance at a glance

```python
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=classes, yticklabels=classes)
```

### 9.2 Pipeline Visualization (`complete_pipeline_visualization.png`)

Shows 5-step pipeline for each tumor class:

| Step | Visual                  | Description                        |
|------|------------------------|------------------------------------|
| 1    | Original Image + BBox  | Full MRI with green bounding box   |
| 2    | Extracted ROI          | Cropped tumor region               |
| 3    | Grayscale ROI          | Converted for GLCM computation     |
| 4    | GLCM Feature Bar Chart | 7 feature values visualized        |
| 5    | Feature Matrix Heatmap | 6 props × 8 configs heatmap        |

### 9.3 ROI Importance (`roi_importance.png`)

Side-by-side comparison:
- Full image vs ROI features
- Shows how background noise affects feature values
- Demonstrates why ROI extraction is critical

### 9.4 Feature Distribution (`analyze_features.py`)

| Output File                          | Content                              |
|-------------------------------------|--------------------------------------|
| `class_distribution.png`            | Bar chart of samples per class       |
| `training_features_(unscaled).png`  | PCA + t-SNE before scaling           |
| `training_features_(scaled).png`    | PCA + t-SNE after scaling            |
| `roi_vs_full_comparison.png`        | Feature comparison ROI vs full image |

---

## 10. Web Application Features

### 10.1 Flask App (`app.py`)

| Feature              | Detail                                      |
|---------------------|---------------------------------------------|
| Framework            | Flask (Python)                              |
| Port                 | 5000                                        |
| Input                | Uploaded MRI image (.jpg)                   |
| Output               | Predicted tumor class                       |
| Model                | Loaded from `brain_tumor_model.pkl`         |
| Preprocessing        | ROI (if XML provided) or full image         |

### 10.2 Running the Web App

```bash
python app.py
# → Open browser: http://localhost:5000
```

---

## 11. CLI Features

### 11.1 Available Scripts

| Script                      | Command                                          | Output                          |
|----------------------------|--------------------------------------------------|---------------------------------|
| `brain_tumor_detection.py` | `python brain_tumor_detection.py`                | Trained model + metrics         |
| `predict_single_image.py`  | `python predict_single_image.py <image_path>`    | Predicted class + visualization |
| `analyze_features.py`      | `python analyze_features.py`                     | Feature analysis plots          |
| `compare_approaches.py`    | `python compare_approaches.py`                   | Original vs optimized report    |
| `visualize_pipeline.py`    | `python visualize_pipeline.py`                   | Pipeline diagrams               |

### 11.2 Dependencies (`requirements.txt`)

| Package          | Version    | Purpose                              |
|-----------------|-----------|--------------------------------------|
| `numpy`          | ≥1.21.0   | Numerical operations                 |
| `opencv-python`  | ≥4.5.0    | Image loading, ROI cropping          |
| `scikit-image`   | ≥0.18.0   | GLCM computation, entropy            |
| `scikit-learn`   | ≥1.0.0    | SVM, StandardScaler, LabelEncoder    |
| `matplotlib`     | ≥3.4.0    | Plotting and visualization           |
| `seaborn`        | ≥0.11.0   | Confusion matrix heatmap             |
| `scipy`          | ≥1.7.0    | Scientific computing support         |

---

## 12. Complete Feature Summary Table

| # | Feature / Component         | Location                      | Status | Impact         |
|---|-----------------------------|-------------------------------|--------|----------------|
| 1 | ROI-based extraction        | `brain_tumor_detection.py`    | ✅     | +10–15% acc    |
| 2 | GLCM Contrast               | `extract_glcm_features()`     | ✅     | Core feature   |
| 3 | GLCM Dissimilarity          | `extract_glcm_features()`     | ✅     | Core feature   |
| 4 | GLCM Homogeneity            | `extract_glcm_features()`     | ✅     | Core feature   |
| 5 | GLCM Energy                 | `extract_glcm_features()`     | ✅     | Core feature   |
| 6 | GLCM Correlation            | `extract_glcm_features()`     | ✅     | Core feature   |
| 7 | GLCM ASM                    | `extract_glcm_features()`     | ✅     | Core feature   |
| 8 | Shannon Entropy             | `extract_glcm_features()`     | ✅     | Extra feature  |
| 9 | Multi-angle GLCM (4 angles) | `extract_glcm_features()`     | ✅     | Robustness     |
| 10| Multi-distance GLCM (d=1,2) | `extract_glcm_features()`     | ✅     | Multi-scale    |
| 11| StandardScaler              | `train()` / `predict()`       | ✅     | +3–5% acc      |
| 12| SVM RBF kernel              | `train()`                     | ✅     | Non-linear sep |
| 13| SVM C=10                    | `train()`                     | ✅     | +3–5% acc      |
| 14| SVM gamma=0.01              | `train()`                     | ✅     | Generalization |
| 15| class_weight='balanced'     | `train()`                     | ✅     | Imbalance fix  |
| 16| LabelEncoder                | `train()` / `predict()`       | ✅     | Class mapping  |
| 17| Model persistence (pkl)     | `save_model()`                | ✅     | Deployment     |
| 18| Scaler persistence (pkl)    | `save_model()`                | ✅     | Consistency    |
| 19| Confusion matrix plot       | `plot_confusion_matrix()`     | ✅     | Evaluation     |
| 20| Pipeline visualization      | `visualize_pipeline.py`       | ✅     | Explainability |
| 21| ROI importance plot         | `visualize_pipeline.py`       | ✅     | Explainability |
| 22| Feature distribution (PCA)  | `analyze_features.py`         | ✅     | Analysis       |
| 23| Feature distribution (t-SNE)| `analyze_features.py`         | ✅     | Analysis       |
| 24| Class distribution plot     | `analyze_features.py`         | ✅     | Analysis       |
| 25| Flask web interface         | `app.py`                      | ✅     | Deployment     |
| 26| Single image prediction     | `predict_single_image.py`     | ✅     | Inference      |
| 27| Approach comparison         | `compare_approaches.py`       | ✅     | Benchmarking   |
| 28| Bounding box validation     | `extract_roi()`               | ✅     | Robustness     |
| 29| Grayscale normalization     | `extract_glcm_features()`     | ✅     | Preprocessing  |
| 30| 49-dim feature vector       | Full pipeline                 | ✅     | Complete repr  |

---

## 📊 Feature Vector at a Glance

```
Input:  MRI Image (640×640×3 RGB)
           ↓  ROI Extraction (XML bounding box)
        Tumor Region (variable size, RGB)
           ↓  Grayscale + Normalize (0–255)
        Grayscale ROI
           ↓  GLCM (2 distances × 4 angles = 8 configs)
        GLCM Matrix (256×256×2×4)
           ↓  Extract 6 properties × 8 configs = 48 values
           ↓  + 1 Entropy value
        Feature Vector (49 dimensions)
           ↓  StandardScaler (mean=0, std=1)
        Scaled Feature Vector (49 dimensions)
           ↓  SVM (RBF, C=10, gamma=0.01, balanced)
Output: Predicted Class (glioma / meningioma / pituitary)
```

---

*Generated for: Brain Tumor Detection Using GLCM Feature Extraction and SVM*
*Dataset Source: Roboflow | Framework: scikit-learn, OpenCV, scikit-image*
