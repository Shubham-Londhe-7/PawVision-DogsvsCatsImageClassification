#############################################################################################################
# Required Python Packages
#############################################################################################################
import os
import cv2
import numpy as np
import joblib
import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import seaborn as sns

from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


#############################################################################################################
# File Paths
#############################################################################################################
DATASET_PATH = "Petimages"
MODEL_PATH = "svm_cats_dogs.joblib"
IMAGE_DIR = "generated_images"


#############################################################################################################
# Constants (OPTIMIZED)
#############################################################################################################
IMG_SIZE = 64
MAX_IMAGES_PER_CLASS = 500   # 🔥 VERY IMPORTANT


#############################################################################################################
# Create image directory
#############################################################################################################
def create_image_directory():
    if not os.path.exists(IMAGE_DIR):
        os.makedirs(IMAGE_DIR)
        print(f"\nImage directory created : {IMAGE_DIR}")
    else:
        print(f"\nImage directory already exists : {IMAGE_DIR}")


#############################################################################################################
# Save plot
#############################################################################################################
def save_plot(file_name):
    path = os.path.join(IMAGE_DIR, file_name)
    plt.savefig(path, dpi=300, bbox_inches='tight')
    print(f"Plot saved : {path}")


#############################################################################################################
# Extract HOG features (LIGHTER)
#############################################################################################################
def extract_hog_features(image):
    return hog(
        image,
        orientations=8,
        pixels_per_cell=(16, 16),   # 🔥 bigger cell → faster
        cells_per_block=(1, 1),
        block_norm='L2-Hys'
    )


#############################################################################################################
# Load dataset safely
#############################################################################################################
def load_dataset(dataset_path):
    X, Y = [], []

    print("\nLoading images and extracting features...")

    class_folders = {
        "Cat": 0,
        "Dog": 1
    }

    for folder, label in class_folders.items():
        folder_path = os.path.join(dataset_path, folder)

        if not os.path.exists(folder_path):
            raise FileNotFoundError(f"Folder not found: {folder_path}")

        files = os.listdir(folder_path)[:MAX_IMAGES_PER_CLASS]

        for file in files:
            img_path = os.path.join(folder_path, file)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            features = extract_hog_features(img)

            X.append(features)
            Y.append(label)

    print(f"Total images loaded: {len(X)}")
    return np.array(X), np.array(Y)


#############################################################################################################
# Train SVM
#############################################################################################################
def train_svm(X_train, Y_train):
    print("\nTraining SVM model...")
    model = SVC(kernel='linear')
    model.fit(X_train, Y_train)
    print("Training completed!")
    return model


#############################################################################################################
# Evaluate model
#############################################################################################################
def evaluate_model(model, X_test, Y_test):
    Y_pred = model.predict(X_test)

    print("\nMODEL EVALUATION")
    print(f"Accuracy : {accuracy_score(Y_test, Y_pred) * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(Y_test, Y_pred, target_names=["Cat", "Dog"]))

    cm = confusion_matrix(Y_test, Y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=["Cat", "Dog"],
                yticklabels=["Cat", "Dog"])
    plt.title("Confusion Matrix - Cats vs Dogs")
    save_plot("confusion_matrix.png")
    plt.show()


#############################################################################################################
# Save model
#############################################################################################################
def save_model(model):
    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved at : {MODEL_PATH}")


#############################################################################################################
# Main
#############################################################################################################
def main():
    border = '-' * 120
    print(border)
    print(" " * 35 + "CATS vs DOGS IMAGE CLASSIFICATION USING SVM")
    print(border)

    create_image_directory()

    X, Y = load_dataset(DATASET_PATH)

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    svm_model = train_svm(X_train, Y_train)
    evaluate_model(svm_model, X_test, Y_test)
    save_model(svm_model)

    print(border)
    print(" " * 45 + "PROGRAM TERMINATED")
    print(border)


#############################################################################################################
# Application Starter
#############################################################################################################
if __name__ == "__main__":
    main()
