🛰️ Aerial Object Classification \& Detection

Bird vs Drone using CNN, EfficientNetB0 \& YOLOv8



Author: P. Rohith

Batch: DSAI / AIML



📌 Project Summary



This project builds a complete AI system to classify and detect aerial objects — Bird or Drone — using Deep Learning.

It includes:

* Image Classification using Custom CNN \& EfficientNetB0
* Object Detection using YOLOv8
* Streamlit Deployment for user-friendly image upload \& prediction



The system can be applied in surveillance, airport safety, and wildlife monitoring.



🚀 Tech Stack

* Python
* TensorFlow / Keras
* EfficientNetB0
* YOLOv8 (Ultralytics)
* OpenCV
* Streamlit



📂 Project Structure

aerial\_project/

│── colab\_notebook.ipynb         

│── requirements.txt             

│── streamlit\_app/

│     ├── app.py                 

│     ├── saved\_models/          

│     └── saved\_models\_yolo/     

└── data/ (NOT included)



📥 Dataset Download



Download the datasets from Google Drive:



👉 https://drive.google.com/drive/folders/1wDdD41LKMTotfwqDbG2CA7bf9P5eo9wS?usp=sharing



Place them inside:



aerial\_project/data/



▶️ Running the Streamlit App

1️⃣ Create \& activate venv

python -m venv venv

venv\\Scripts\\activate



2️⃣ Install dependencies

pip install -r requirements.txt



3️⃣ Run Streamlit

streamlit run streamlit\_app/app.py



🧠 Business Insight / Conclusion



This project provides a practical AI solution for aerial monitoring.

It helps:

* Prevent bird-strike accidents in airports
* Detect illegal drones in restricted airspace
* Monitor wildlife activity
* Assist environmental studies
* The combination of classification + YOLO makes the system accurate, fast, and ready for real-world deployment.
