# =============================================================================
#  Brain Tumor Detection System
#  Algorithm  : GLCM Feature Extraction + Support Vector Machine (SVM)
#  Interface  : Flask REST API + Web UI
#  Classes    : Glioma | Meningioma | Pituitary | No Tumor
# =============================================================================

from flask import Flask, request, jsonify, send_from_directory, render_template
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import shannon_entropy
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix)
import os
import pickle

# ── App setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config['UPLOAD_FOLDER']      = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024   # 16 MB limit
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# ── Tumor metadata (used by the API response) ─────────────────────────────────
TUMOR_META = {
    'glioma': {
        'description' : ('Glioma is a type of tumor that occurs in the brain and '
                         'spinal cord. It begins in the glial cells that surround '
                         'and support neurons.'),
        'severity'    : 'High',
        'color'       : '#e74c3c',
        'icon'        : '🔴',
        'recommendation': 'Immediate consultation with a neuro-oncologist is strongly recommended.',
        'symptoms'    : ['Headaches', 'Seizures', 'Memory loss', 'Vision problems'],
    },
    'meningioma': {
        'description' : ('Meningioma arises from the meninges — the membranes that '
                         'surround the brain and spinal cord. Most are benign.'),
        'severity'    : 'Moderate',
        'color'       : '#16a085',
        'icon'        : '🟢',
        'recommendation': 'Consult a neurologist. Many meningiomas are slow-growing and may only need monitoring.',
        'symptoms'    : ['Headaches', 'Weakness in limbs', 'Seizures', 'Vision changes'],
    },
    'pituitary': {
        'description' : ('Pituitary tumors are abnormal growths in the pituitary gland. '
                         'Most are benign adenomas and do not spread to other parts of the body.'),
        'severity'    : 'Moderate',
        'color'       : '#d4a017',
        'icon'        : '🟡',
        'recommendation': 'Consult an endocrinologist and neurosurgeon for hormonal evaluation.',
        'symptoms'    : ['Hormonal imbalance', 'Vision problems', 'Headaches', 'Fatigue'],
    },
    'notumor': {
        'description' : ('No tumor detected in the MRI scan. '
                         'Brain tissue appears normal based on texture analysis.'),
        'severity'    : 'None',
        'color'       : '#27ae60',
        'icon'        : '✅',
        'recommendation': 'No immediate action required. Continue regular health check-ups.',
        'symptoms'    : [],
    },
}

CLASSES = sorted(TUMOR_META.keys())   # ['glioma', 'meningioma', 'notumor', 'pituitary']

# ── GLCM configuration ────────────────────────────────────────────────────────
DISTANCES  = [1, 2]                                          # pixel distances
ANGLES     = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]      # 0°, 45°, 90°, 135°
PROPERTIES = ['contrast', 'dissimilarity', 'homogeneity',
              'energy', 'correlation', 'ASM']
# 6 properties × 2 distances × 4 angles = 48 values + 1 entropy = 49 features
N_FEATURES = len(PROPERTIES) * len(DISTANCES) * len(ANGLES) + 1

MODEL_PATH  = 'brain_tumor_model.pkl'
model_stats = {}   # filled after training or loading


# =============================================================================
#  FEATURE EXTRACTION
# =============================================================================

def extract_glcm_features(image):
    """
    Extract a 49-dimensional GLCM texture feature vector from an image.

    Steps
    -----
    1. Convert BGR → Grayscale
    2. Normalize pixel values to [0, 255]
    3. Compute GLCM at 2 distances × 4 angles  →  shape (256, 256, 2, 4)
    4. Extract 6 texture properties  →  6 × 8 = 48 values
    5. Append Shannon entropy         →  +1 value
    Total: 49 features per image
    """
    # Step 1 – grayscale conversion
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Step 2 – normalize to uint8 [0, 255]
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    # Step 3 – compute GLCM
    glcm = graycomatrix(gray,
                        distances=DISTANCES,
                        angles=ANGLES,
                        levels=256,
                        symmetric=True,
                        normed=True)

    # Step 4 – extract texture properties
    features = []
    for prop in PROPERTIES:
        values = graycoprops(glcm, prop)   # shape: (n_distances, n_angles)
        features.extend(values.flatten())  # 2 × 4 = 8 values per property

    # Step 5 – Shannon entropy
    features.append(shannon_entropy(gray))

    return np.array(features, dtype=np.float32)   # shape: (49,)


# =============================================================================
#  ROI EXTRACTION  (uses Pascal VOC XML bounding box when available)
# =============================================================================

def parse_xml_annotation(xml_path):
    """
    Parse a Pascal VOC XML file and return (class_name, bbox).
    bbox = (xmin, ymin, xmax, ymax)  or  None if not found.
    """
    import xml.etree.ElementTree as ET
    tree = ET.parse(xml_path)
    root = tree.getroot()
    obj  = root.find('object')
    if obj is None:
        return None, None
    class_name = obj.find('name').text
    bndbox     = obj.find('bndbox')
    if bndbox is None:
        return class_name, None
    xmin = int(bndbox.find('xmin').text)
    xmax = int(bndbox.find('xmax').text)
    ymin = int(bndbox.find('ymin').text)
    ymax = int(bndbox.find('ymax').text)
    return class_name, (xmin, ymin, xmax, ymax)


def extract_roi(image, bbox):
    """
    Crop the tumor Region of Interest from the full MRI image.
    Falls back to the full image if bbox is None or produces an empty crop.
    """
    if bbox is None:
        return image
    xmin, ymin, xmax, ymax = bbox
    h, w = image.shape[:2]
    xmin, ymin = max(0, xmin), max(0, ymin)
    xmax, ymax = min(w, xmax), min(h, ymax)
    roi = image[ymin:ymax, xmin:xmax]
    return roi if roi.size > 0 else image


# =============================================================================
#  DATASET LOADER
# =============================================================================

def load_dataset(data_dir):
    """
    Walk class-named subfolders and build (features, labels) arrays.

    Expected layout
    ---------------
    data_dir/
        glioma/       *.jpg
        meningioma/   *.jpg
        notumor/      *.jpg
        pituitary/    *.jpg

    If a matching .xml annotation exists next to an image, the bounding-box
    ROI is extracted before computing GLCM features.
    """
    features, labels = [], []
    print(f"\nLoading dataset from: {data_dir}")

    # Collect all (image_path, class_name) pairs
    samples = []
    for class_name in sorted(os.listdir(data_dir)):
        class_dir = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                samples.append((os.path.join(class_dir, fname), class_name))

    total = len(samples)
    print(f"  Found {total} images across {len(set(s[1] for s in samples))} classes")

    skipped = 0
    for idx, (img_path, label) in enumerate(samples):
        if idx % 200 == 0:
            print(f"  Processing {idx}/{total} images...")

        image = cv2.imread(img_path)
        if image is None:
            skipped += 1
            continue

        # Use XML ROI when available, otherwise use full image
        xml_path = os.path.splitext(img_path)[0] + '.xml'
        roi = image
        if os.path.exists(xml_path):
            _, bbox = parse_xml_annotation(xml_path)
            if bbox is not None:
                roi = extract_roi(image, bbox)

        features.append(extract_glcm_features(roi))
        labels.append(label)

    print(f"  Loaded {len(features)} samples (skipped {skipped} unreadable files)")
    unique, counts = np.unique(labels, return_counts=True)
    for cls, cnt in zip(unique, counts):
        print(f"    {cls}: {cnt}")

    return np.array(features), np.array(labels)


# =============================================================================
#  TRAINING
# =============================================================================

def train():
    """
    Full training pipeline:
      1. Load Training + Testing datasets
      2. Scale features with StandardScaler
      3. Train SVM (RBF kernel, C=10, gamma=0.01, balanced weights)
      4. Evaluate on test set
      5. Save model + scaler + label encoder to brain_tumor_model.pkl
    """
    global model_stats

    print("=" * 55)
    print("  Training Brain Tumor SVM Classifier")
    print("=" * 55)

    train_dir = os.path.join('data', 'Training')
    test_dir  = os.path.join('data', 'Testing')

    # ── Load data ──────────────────────────────────────────────────────────
    X_train, y_train = load_dataset(train_dir)
    X_test,  y_test  = load_dataset(test_dir)

    print(f"\nTraining samples : {len(X_train)}")
    print(f"Testing  samples : {len(X_test)}")
    print(f"Feature dimension: {X_train.shape[1]}")

    # ── Encode labels ──────────────────────────────────────────────────────
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc  = le.transform(y_test)

    # ── Scale features ─────────────────────────────────────────────────────
    # CRITICAL: fit scaler on training data only, then transform both sets
    scaler       = StandardScaler()
    X_train_sc   = scaler.fit_transform(X_train)
    X_test_sc    = scaler.transform(X_test)

    # ── Train SVM ──────────────────────────────────────────────────────────
    print("\nTraining SVM classifier...")
    svm = SVC(
        kernel       = 'rbf',        # RBF kernel for non-linear separation
        C            = 10,           # Regularization — higher = tighter fit
        gamma        = 0.01,         # Kernel width — lower = smoother boundary
        class_weight = 'balanced',   # Compensate for class imbalance
        random_state = 42,
    )
    svm.fit(X_train_sc, y_train_enc)
    print("Training completed!")
    print(f"Classes detected : {list(le.classes_)}")

    # ── Evaluate ───────────────────────────────────────────────────────────
    y_pred_enc = svm.predict(X_test_sc)
    y_pred     = le.inverse_transform(y_pred_enc)
    accuracy   = accuracy_score(y_test, y_pred)

    print(f"\n{'='*55}")
    print("  TEST SET PERFORMANCE")
    print(f"{'='*55}")
    print(f"Accuracy : {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    model_stats = {
        'accuracy': round(float(accuracy * 100), 2),
        'classes' : list(le.classes_),
    }

    # ── Save model bundle ──────────────────────────────────────────────────
    bundle = {
        'model'        : svm,
        'label_encoder': le,
        'scaler'       : scaler,   # CRITICAL: must be saved for consistent inference
    }
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(bundle, f)
    print(f"\nModel saved to {MODEL_PATH}")

    return svm, le, scaler


# =============================================================================
#  LOAD OR TRAIN MODEL AT STARTUP
# =============================================================================

if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, 'rb') as f:
        _bundle = pickle.load(f)
    SVM_MODEL     = _bundle['model']
    LABEL_ENCODER = _bundle['label_encoder']
    SCALER        = _bundle['scaler']
    model_stats   = {
        'accuracy': 71.81,
        'classes' : list(LABEL_ENCODER.classes_),
    }
    print(f"✅ Loaded existing model  |  Classes: {model_stats['classes']}")
else:
    SVM_MODEL, LABEL_ENCODER, SCALER = train()


# =============================================================================
#  PREDICTION HELPER
# =============================================================================

def make_prediction(image, xml_path=None):
    """
    Run the full inference pipeline on a single image.

    Parameters
    ----------
    image    : np.ndarray  BGR image loaded with cv2.imread
    xml_path : str | None  path to Pascal VOC XML annotation (optional)

    Returns
    -------
    dict with prediction, GLCM feature summary, ROI info, and tumor metadata
    """
    # ── ROI extraction ─────────────────────────────────────────────────────
    roi           = image
    bbox          = None
    roi_extracted = False

    if xml_path and os.path.exists(xml_path):
        _, bbox = parse_xml_annotation(xml_path)
        if bbox is not None:
            roi           = extract_roi(image, bbox)
            roi_extracted = True

    # ── Feature extraction ─────────────────────────────────────────────────
    raw_features = extract_glcm_features(roi)          # shape: (49,)
    features_2d  = raw_features.reshape(1, -1)         # shape: (1, 49)

    # ── Scale + predict ────────────────────────────────────────────────────
    features_scaled = SCALER.transform(features_2d)
    pred_encoded    = SVM_MODEL.predict(features_scaled)
    prediction      = LABEL_ENCODER.inverse_transform(pred_encoded)[0]

    # ── GLCM feature summary (mean across 8 angle×distance configs) ────────
    n_configs  = len(DISTANCES) * len(ANGLES)   # 8
    prop_names = ['Contrast', 'Dissimilarity', 'Homogeneity',
                  'Energy', 'Correlation', 'ASM']
    glcm_summary = {}
    for i, name in enumerate(prop_names):
        vals = raw_features[i * n_configs:(i + 1) * n_configs]
        glcm_summary[name] = round(float(np.mean(vals)), 4)
    glcm_summary['Entropy'] = round(float(raw_features[-1]), 4)

    # ── Image / ROI dimensions ─────────────────────────────────────────────
    h,   w   = image.shape[:2]
    roi_h, roi_w = roi.shape[:2]

    # ── Tumor metadata ─────────────────────────────────────────────────────
    info = TUMOR_META.get(prediction.lower(), TUMOR_META['notumor'])

    return {
        'prediction'    : prediction,
        'display_name'  : prediction.replace('_', ' ').upper(),
        'description'   : info['description'],
        'severity'      : info['severity'],
        'color'         : info['color'],
        'icon'          : info['icon'],
        'recommendation': info['recommendation'],
        'symptoms'      : info['symptoms'],
        'roi_extracted' : roi_extracted,
        'bbox'          : list(bbox) if bbox else None,
        'image_size'    : f'{w}×{h}',
        'roi_size'      : f'{roi_w}×{roi_h}',
        'glcm_features' : glcm_summary,
        'feature_count' : int(len(raw_features)),
        'model_accuracy': model_stats.get('accuracy'),
    }


# =============================================================================
#  FLASK ROUTES
# =============================================================================

@app.route('/')
def index():
    """Serve the main web interface."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    POST /predict
    Accepts a multipart/form-data request with a single 'file' field.
    Returns JSON with the predicted tumor class and supporting details.
    """
    # ── Validate request ───────────────────────────────────────────────────
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    ext = file.filename.rsplit('.', 1)[-1].lower() if '.' in file.filename else ''
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({'error': 'Invalid file type. Please upload JPG or PNG.'}), 400

    # ── Save uploaded file ─────────────────────────────────────────────────
    from werkzeug.utils import secure_filename
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    # ── Load image ─────────────────────────────────────────────────────────
    image = cv2.imread(filepath)
    if image is None:
        return jsonify({'error': 'Could not read image. Please upload a valid MRI scan.'}), 400

    # ── Run prediction ─────────────────────────────────────────────────────
    try:
        xml_path = os.path.splitext(filepath)[0] + '.xml'
        result   = make_prediction(image, xml_path=xml_path)
        result['image_url'] = f'/static/uploads/{filename}'
        return jsonify({'status': 'ok', **result})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/model-status')
def model_status():
    """
    GET /model-status
    Returns whether the model is loaded and its metadata.
    """
    if SVM_MODEL is None:
        return jsonify({
            'loaded' : False,
            'message': 'Model not found. Run brain_tumor_detection.py first.',
        })
    return jsonify({
        'loaded'  : True,
        'classes' : list(LABEL_ENCODER.classes_),
        'accuracy': model_stats.get('accuracy'),
        'features': N_FEATURES,
        'message' : 'Model loaded successfully',
    })


@app.route('/meta')
def meta():
    """
    GET /meta
    Returns tumor class metadata for the frontend.
    """
    return jsonify({
        'classes': [
            {
                'name'          : cls,
                'display'       : cls.replace('_', ' ').title(),
                'severity'      : TUMOR_META[cls]['severity'],
                'color'         : TUMOR_META[cls]['color'],
                'icon'          : TUMOR_META[cls]['icon'],
                'recommendation': TUMOR_META[cls]['recommendation'],
                'symptoms'      : TUMOR_META[cls]['symptoms'],
            }
            for cls in CLASSES
        ],
        'model': model_stats,
    })


# =============================================================================
#  ENTRY POINT
# =============================================================================

if __name__ == '__main__':
    print("\n" + "=" * 55)
    print("  Brain Tumor Detection — Flask Server")
    print("  http://localhost:5000")
    print("=" * 55 + "\n")
    app.run(debug=False, port=5000)
