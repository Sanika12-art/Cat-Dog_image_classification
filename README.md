# 🐱🐶 Cat vs Dog Image Classification (AI Project)

## 📌 Project Overview
This project is a real-world AI image classification system that classifies images as **Cat** or **Dog** using a **Convolutional Neural Network (CNN)**. The model is built, trained, and tested using **TensorFlow (Keras)** and works on custom user-provided images.

---

## 🚀 Technologies Used
- Python  
- TensorFlow / Keras  
- Convolutional Neural Networks (CNN)  
- NumPy  
- VS Code  

---

## 🧠 Model Details
- Input Image Size: 128 × 128  
- Architecture: CNN with Convolution, MaxPooling, Flatten, Dense layers  
- Output: Binary Classification (Cat / Dog)  
- Loss Function: Binary Crossentropy  
- Optimizer: Adam  

---

## 📂 Dataset
- Microsoft Research – Cats vs Dogs Dataset  
- Approx. 25,000 labeled images  
- Dataset Source:  
  https://www.microsoft.com/en-us/download/details.aspx?id=54765  

The dataset is organized into training folders for cats and dogs.

---

## 🗂️ Project Structure
cat_dog_project/
│
├── data/
│ └── train/
│ ├── cat/
│ └── dog/
│
├── train.py # Model training script
├── predict.py # Image prediction script
├── requirements.txt
├── README.md


---

## ⚙️ How to Run the Project

### 1️⃣ Install Dependencies
pip install -r requirements.txt


### 2️⃣ Train the Model
python train.py


### 3️⃣ Predict on New Images
- Place the image in the project folder
- Update image path in `predict.py`

python predict.py


---

## ✅ Sample Output
Prediction: Cat
Prediction: Dog


---

## 📌 Key Learning Outcomes
- Practical implementation of Convolutional Neural Networks
- Image preprocessing and normalization
- Model training and evaluation
- Real-world AI project workflow

---

## 👤 Author
**Sanika Patil**  
AI / ML Enthusiast | Python Developer
