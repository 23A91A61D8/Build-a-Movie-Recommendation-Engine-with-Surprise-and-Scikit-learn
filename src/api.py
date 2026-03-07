from fastapi import FastAPI
import pandas as pd

app = FastAPI()

# Load recommendation files
svd_recs = pd.read_csv("output/svd_recommendations.csv")
cold_start = pd.read_csv("output/cold_start_recommendations.csv")

# Load processed dataset to check users
df = pd.read_csv("data/processed_movies.csv")
existing_users = df["user_id"].unique()

# ------------------------------
# Health Check Endpoint
# ------------------------------

@app.get("/health")
def health_check():
    return {"status": "ok"}

# ------------------------------
# Recommendation Endpoint
# ------------------------------

@app.get("/recommendations/{user_id}")
def get_recommendations(user_id: int):

    # If user exists -> use SVD recommendations
    if user_id in existing_users:

        recs = svd_recs.head(10)

        return {
            "user_id": user_id,
            "recommendations": recs.to_dict(orient="records")
        }

    # If user does not exist -> cold start
    else:

        recs = cold_start.head(10)

        return {
            "user_id": user_id,
            "recommendations": recs.to_dict(orient="records")
        }