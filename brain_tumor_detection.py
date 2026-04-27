import os
import numpy as np
import cv2
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import shannon_entropy
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import xml.etree.ElementTree as ET
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

class BrainTumorDetector:
    def __init__(self):
        self.model = None
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        
    def extract_glcm_features(self, image, distances=[1, 2], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
        """Extract enhanced GLCM texture features from image"""
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Normalize to 0-255 range
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        
        # Compute GLCM with multiple distances for richer texture representation
        glcm = graycomatrix(gray, distances=distances, angles=angles, 
                           levels=256, symmetric=True, normed=True)
        
        # Extract enhanced feature set
        features = []
        properties = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM']
        
        for prop in properties:
            feature = graycoprops(glcm, prop)
            features.extend(feature.flatten())
        
        # Add entropy as additional texture feature
        entropy = shannon_entropy(gray)
        features.append(entropy)
        
        return np.array(features)
    
    def parse_xml_annotation(self, xml_path):
        """Parse XML annotation to get class label and bounding box"""
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        # Get the class name and bounding box from the first object
        obj = root.find('object')
        if obj is not None:
            class_name = obj.find('name').text
            
            # Extract bounding box coordinates
            bndbox = obj.find('bndbox')
            if bndbox is not None:
                xmin = int(bndbox.find('xmin').text)
                xmax = int(bndbox.find('xmax').text)
                ymin = int(bndbox.find('ymin').text)
                ymax = int(bndbox.find('ymax').text)
                bbox = (xmin, ymin, xmax, ymax)
                return class_name, bbox
            return class_name, None
        return None, None
    
    def extract_roi(self, image, bbox):
        """Extract Region of Interest (tumor region) from image using bounding box"""
        if bbox is None:
            return image
        
        xmin, ymin, xmax, ymax = bbox
        
        # Add boundary check
        h, w = image.shape[:2]
        xmin = max(0, xmin)
        ymin = max(0, ymin)
        xmax = min(w, xmax)
        ymax = min(h, ymax)
        
        # Crop the tumor region
        roi = image[ymin:ymax, xmin:xmax]
        
        # Ensure ROI is not empty
        if roi.size == 0:
            return image
        
        return roi
    
    def load_dataset(self, data_dir):
        """Load images from class-named subfolders and extract GLCM features.

        Expects the layout:
            data_dir/
              <class_name>/
                image1.jpg
                image2.jpg
                ...

        The subfolder name is used as the label (no XML annotations required).
        If a matching .xml annotation exists alongside an image it is used to
        extract a bounding-box ROI; otherwise the full image is used.
        """
        features = []
        labels   = []

        print(f"\nLoading dataset from: {data_dir}")

        # Collect (image_path, label) pairs by walking class subfolders
        samples = []
        for class_name in sorted(os.listdir(data_dir)):
            class_dir = os.path.join(data_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            img_files = [
                f for f in os.listdir(class_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ]
            for img_file in img_files:
                samples.append((os.path.join(class_dir, img_file), class_name))

        total = len(samples)
        print(f"  Found {total} images across {len(set(s[1] for s in samples))} classes")

        skipped = 0
        for idx, (img_path, label) in enumerate(samples):
            if idx % 200 == 0:
                print(f"  Processing {idx}/{total} images…")

            image = cv2.imread(img_path)
            if image is None:
                skipped += 1
                continue

            # Use XML bounding-box ROI when available, otherwise full image
            xml_path = os.path.splitext(img_path)[0] + '.xml'
            roi = image
            if os.path.exists(xml_path):
                _, bbox = self.parse_xml_annotation(xml_path)
                if bbox is not None:
                    roi = self.extract_roi(image, bbox)

            feature_vector = self.extract_glcm_features(roi)
            features.append(feature_vector)
            labels.append(label)

        print(f"  Loaded {len(features)} samples (skipped {skipped} unreadable files)")
        # Print per-class breakdown
        unique, counts = np.unique(labels, return_counts=True)
        for cls, cnt in zip(unique, counts):
            print(f"    {cls}: {cnt}")

        return np.array(features), np.array(labels)
    
    def train(self, X_train, y_train):
        """Train SVM classifier with optimized hyperparameters"""
        print("\nTraining SVM classifier with optimized hyperparameters...")
        
        # Encode labels
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        
        # 🔥 CRITICAL: Apply feature scaling for SVM stability
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # 🔥 CRITICAL: Train SVM with optimized hyperparameters and class balancing
        self.model = SVC(
            kernel='rbf',           # RBF kernel for non-linear separation
            C=10,                   # Optimized regularization parameter
            gamma=0.01,             # Optimized kernel coefficient
            class_weight='balanced', # Handle class imbalance
            random_state=42
        )
        self.model.fit(X_train_scaled, y_train_encoded)
        
        print("Training completed!")
        print(f"Classes detected: {self.label_encoder.classes_}")
        print(f"Feature dimension: {X_train.shape[1]}")
    
    def predict(self, X_test):
        """Predict using trained model with proper scaling"""
        # Apply the same scaling used during training
        X_test_scaled = self.scaler.transform(X_test)
        y_pred_encoded = self.model.predict(X_test_scaled)
        y_pred = self.label_encoder.inverse_transform(y_pred_encoded)
        return y_pred
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\nAccuracy: {accuracy * 100:.2f}%")
        
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred, labels=self.label_encoder.classes_)
        
        return accuracy, cm, y_pred
    
    def plot_confusion_matrix(self, cm, classes):
        """Plot confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=classes, yticklabels=classes)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png')
        print("Confusion matrix saved as 'confusion_matrix.png'")
    
    def save_model(self, filepath='brain_tumor_model.pkl'):
        """Save trained model with scaler and label encoder"""
        model_data = {
            'model': self.model,
            'label_encoder': self.label_encoder,
            'scaler': self.scaler  # 🔥 CRITICAL: Save scaler for consistent preprocessing
        }
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath='brain_tumor_model.pkl'):
        """Load trained model with scaler and label encoder"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.model = data['model']
            self.label_encoder = data['label_encoder']
            self.scaler = data['scaler']  # 🔥 CRITICAL: Load scaler for consistent preprocessing
        print(f"Model loaded from {filepath}")


def main():
    """Full training pipeline using the class-subfolder dataset layout.

    Expected on disk:
        data/Training/{glioma,meningioma,notumor,pituitary}/*.jpg
        data/Testing/{glioma,meningioma,notumor,pituitary}/*.jpg
    """
    detector = BrainTumorDetector()

    # ── Load data ──────────────────────────────────────────────────────────
    train_dir = os.path.join('data', 'Training')
    test_dir  = os.path.join('data', 'Testing')

    X_train, y_train = detector.load_dataset(train_dir)
    X_test,  y_test  = detector.load_dataset(test_dir)

    print(f"\nTraining samples : {len(X_train)}")
    print(f"Testing  samples : {len(X_test)}")

    # ── Train ──────────────────────────────────────────────────────────────
    detector.train(X_train, y_train)

    # ── Evaluate on test set ───────────────────────────────────────────────
    print("\n" + "="*50)
    print("TEST SET PERFORMANCE")
    print("="*50)
    test_accuracy, test_cm, _ = detector.evaluate(X_test, y_test)

    # ── Confusion matrix ───────────────────────────────────────────────────
    classes = detector.label_encoder.classes_
    detector.plot_confusion_matrix(test_cm, classes)

    # ── Save model ─────────────────────────────────────────────────────────
    detector.save_model()

    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"Test Accuracy  : {test_accuracy * 100:.2f}%")
    print(f"Classes        : {list(classes)}")


if __name__ == "__main__":
    main()
