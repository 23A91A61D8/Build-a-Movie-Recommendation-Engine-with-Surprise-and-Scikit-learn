import pandas as pd
import os

# Ensure output folder exists
os.makedirs("output", exist_ok=True)

# Load processed dataset
df = pd.read_csv("data/processed_movies.csv")

# ----------------------------------
# Calculate average movie ratings
# ----------------------------------

movie_ratings = df.groupby(["movie_id", "title"])["rating"].mean().reset_index()

movie_ratings = movie_ratings.rename(columns={"rating": "average_rating"})

# ----------------------------------
# Sort by highest rating
# ----------------------------------

top_movies = movie_ratings.sort_values(
    by="average_rating",
    ascending=False
).head(10)

# ----------------------------------
# Save cold-start recommendations
# ----------------------------------

top_movies.to_csv(
    "output/cold_start_recommendations.csv",
    index=False
)

print("Cold-start recommendations saved successfully")