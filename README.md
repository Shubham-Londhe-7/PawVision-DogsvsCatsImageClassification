# Cats vs Dogs Image Classification using SVM

This project implements **image classification of Cats and Dogs** using a
**Support Vector Machine (SVM)** classifier with **HOG (Histogram of Oriented Gradients)**
feature extraction. The project uses a classical machine learning approach
instead of deep learning, making it suitable for academic and practical purposes.

---

## 📌 Project Objectives

- Classify images into Cat or Dog categories
- Extract image features using HOG
- Train a Support Vector Machine (SVM) classifier
- Handle corrupted images safely
- Save the trained model using joblib
- Automatically save evaluation plots

---

## 📊 Dataset Information

**Dataset Name:** Dogs vs Cats  
**Source:** Kaggle  
**Link:**  
https://www.kaggle.com/c/dogs-vs-cats/data

### Dataset Structure Used

Petimages/
├── Cat/
│   ├── cat.0.jpg
│   ├── cat.1.jpg
│
└── Dog/
    ├── dog.0.jpg
    ├── dog.1.jpg

---

## 🧠 Methodology

1. Load images from Cat and Dog folders
2. Convert images to grayscale
3. Resize images to fixed dimensions
4. Extract HOG features
5. Split data into training and testing sets
6. Train SVM classifier
7. Evaluate model performance
8. Save trained model
9. Save confusion matrix plot

---

## 📁 Project Structure

Task3/
│
├── CatsDogsSVM.py
├── requirements.txt
│
├── Petimages/
│   ├── Cat/
│   └── Dog/
│
└── generated_images/
    └── confusion_matrix.png

---

## ⚙️ Installation & Setup

### Install Required Libraries

pip install -r requirements.txt

### Download Dataset

- Download the dataset from Kaggle
- Extract images into the Petimages folder
- Ensure Cat and Dog images are in separate subfolders

---

## ▶️ How to Run the Program

python CatsDogsSVM.py

---

## 📈 Evaluation Metrics

- Accuracy
- Classification Report
- Confusion Matrix (saved automatically)

---

## 💾 Model Persistence

- The trained SVM model is saved as:
  svm_cats_dogs.joblib

---

## 🛠️ Technologies Used

- Python
- NumPy
- OpenCV
- Scikit-image
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

---

## 🎓 Academic Relevance

This project is suitable for:
- Machine Learning Laboratory
- Computer Vision Laboratory
- Mini Project
- SPPU Practical Examination

---

## 👨‍💻 Author

Shubham Londhe  
Date: 10/11/2025

---

## ✅ Conclusion

This project demonstrates a complete classical machine learning pipeline for
image classification using SVM and HOG, including preprocessing, training,
evaluation, and model persistence.
