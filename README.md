# Build-a-Movie-Recommendation-Engine-with-Surprise-and-Scikit-learn

## 📌 Overview

This project implements a **Movie Recommendation System** using multiple recommendation techniques such as **Collaborative Filtering**, **Matrix Factorization (SVD)**, and **Content-Based Filtering**.
The system recommends movies to users based on their preferences and historical ratings.

The project uses the **MovieLens 100K dataset** and demonstrates how modern platforms like **Netflix and Amazon** build personalized recommendation systems.

The system is fully containerized using **Docker** and exposes recommendation results through a **FastAPI REST API**.

---

# 🚀 Features

* User-Based Collaborative Filtering
* Item-Based Collaborative Filtering
* Matrix Factorization (SVD)
* Content-Based Filtering
* Cold-Start Recommendation Strategy
* Model Evaluation Metrics
* REST API using FastAPI
* Dockerized Deployment
* Automated pipeline execution

---

# 🗂 Project Structure

```
Movie Recommendation Engine
│
├── data/
│   ├── u.data
│   ├── u.item
│   ├── u.user
│   └── processed_movies.csv
│
├── output/
│   ├── user_based_recommendations.csv
│   ├── item_based_recommendations.csv
│   ├── svd_recommendations.csv
│   ├── content_based_recommendations.csv
│   ├── cold_start_recommendations.csv
│   └── evaluation_metrics.json
│
├── src/
│   ├── api.py
│   ├── cold_start.py
│   ├── data_preprocessing.py
│   ├── evaluate.py
│   └── models.py
│
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── requirements.txt
└── README.md
```

---

# 📊 Dataset

Dataset used: **MovieLens 100K Dataset**

It contains:

* **100,000 ratings**
* **943 users**
* **1682 movies**

Files used in the project:

```
u.data  → User ratings
u.item  → Movie information
u.user  → User metadata
```

---

# ⚙️ System Workflow

The project pipeline follows these steps:

1. **Data Preprocessing**

   * Load MovieLens dataset
   * Merge movie metadata with user ratings
   * Create cleaned dataset

2. **Recommendation Models**

   * User-Based Collaborative Filtering
   * Item-Based Collaborative Filtering
   * Matrix Factorization (SVD)
   * Content-Based Filtering

3. **Model Evaluation**

   * RMSE
   * Precision@10
   * NDCG@10

4. **Cold-Start Strategy**

   * Recommend top-rated movies for new users

5. **API Deployment**

   * Serve recommendations via FastAPI

6. **Docker Deployment**

   * Run the entire pipeline using Docker Compose

---

# 🤖 Recommendation Models

## 1️⃣ User-Based Collaborative Filtering

Finds users with similar preferences and recommends movies liked by similar users.

Output file:

```
output/user_based_recommendations.csv
```

---

## 2️⃣ Item-Based Collaborative Filtering

Recommends movies similar to those the user previously liked.

Output file:

```
output/item_based_recommendations.csv
```

---

## 3️⃣ Matrix Factorization (SVD)

Uses latent factor decomposition to capture hidden relationships between users and movies.

Output file:

```
output/svd_recommendations.csv
```

---

## 4️⃣ Content-Based Filtering

Uses movie metadata (genres) to recommend similar movies.

Output file:

```
output/content_based_recommendations.csv
```

---

# 📈 Model Evaluation

Models are evaluated using:

* **RMSE (Root Mean Squared Error)**
* **Precision@10**
* **NDCG@10**

Evaluation results are saved in:

```
output/evaluation_metrics.json
```

Example:

```json
{
  "user_based_cf": {
    "rmse": 0.417,
    "precision_at_10": 0.642,
    "ndcg_at_10": 0.874
  },
  "svd": {
    "rmse": 0.396,
    "precision_at_10": 0.813,
    "ndcg_at_10": 0.765
  }
}
```

---

# 🆕 Cold-Start Problem

For users with **no interaction history**, the system recommends movies with the **highest average ratings**.

Output file:

```
output/cold_start_recommendations.csv
```

---

# 🌐 API Endpoints

The project exposes REST API endpoints using **FastAPI**.

---

## Health Check

```
GET /health
```

Response:

```json
{"status": "ok"}
```

---

## Get Movie Recommendations

```
GET /recommendations/{user_id}
```

Example:

```
http://localhost:8000/recommendations/1
```

Response:

```json
{
  "user_id": 1,
  "recommendations": [
    {
      "movie_id": 50,
      "title": "Star Wars (1977)",
      "estimated_rating": 4.8
    }
  ]
}
```

---

## Cold Start Example

```
GET /recommendations/9999
```

Returns top-rated movies for new users.

---

# 🐳 Running the Project with Docker

## Build and Run

```
docker-compose up --build
```

This command will:

* Build the Docker image
* Install dependencies
* Run preprocessing
* Train recommendation models
* Generate evaluation metrics
* Start FastAPI server

---

## Access API

Open browser:

```
http://localhost:8000/health
```

---

# 📦 Dependencies

Main libraries used:

* Python
* Pandas
* NumPy
* Scikit-learn
* FastAPI
* Uvicorn
* Docker

Dependencies are listed in:

```
requirements.txt
```

---

# 🎯 Key Learnings

This project demonstrates:

* Recommendation system algorithms
* Collaborative filtering techniques
* Matrix factorization methods
* API development with FastAPI
* Containerization using Docker
* End-to-end machine learning pipeline deployment

---

