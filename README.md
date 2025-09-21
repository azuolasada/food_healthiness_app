# 🥦 Food Healthiness Classifier
[![Python](https://img.shields.io/badge/python-3.11-blue.svg)]()
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)]()
[![Streamlit](https://img.shields.io/badge/Streamlit-1.25+-red.svg)]()
[![Docker](https://img.shields.io/badge/Docker-Compose-blue.svg)]()
> Upload a picture of food and find out if it’s **Healthy 🥦** or **Unhealthy 🍔**.


- **Backend:** FastAPI for serving predictions via REST API  
- **Frontend:** Streamlit UI for uploading images and viewing results
- **Deployment:** Docker Compose for easy multi-container setup

## Demo
![Demo](demo.gif)

## Modelling
Model used: EfficientNet-B4
Food images were used from [OpenFoodFacts](https://world.openfoodfacts.org/).

Food products with Nutriscore grade A & B were classified as healthy, 
D & E were classified as unhealthy, C was excluded.

### Training Strategy
- **Phase 1:** Train only classification head  
  - 20 epochs, LR = 1e-3  
- **Phase 2:** Unfreeze last 2 layers  
  - 30 epochs, LR = 1e-3 (head), 1e-4 (unfrozen layers)  
- **Phase 3:** Unfreeze all layers  
  - 40 epochs, LR = 1e-3 (head), 1e-5 (other layers)  

### Validation
| Dataset   | Accuracy | F1   |
|-----------|----------|------|
| Validation| 74.9%    | 75.3%|
| Test      | 74.2%    | 74.5%|

## Setup
Build and run with Docker Compose
```bash
docker compose up --build
```

App is now available at:  
- Frontend (Streamlit): [http://localhost:8501](http://localhost:8501)  
- Backend (FastAPI docs): [http://localhost:8000/docs](http://localhost:8000/docs) 

