import pandas as pd

# ==============================
# Load Ratings Data (u.data)
# ==============================

ratings = pd.read_csv(
    "data/u.data",
    sep="\t",
    names=["user_id", "movie_id", "rating", "timestamp"]
)

# ==============================
# Load Movie Metadata (u.item)
# ==============================

movies = pd.read_csv(
    "data/u.item",
    sep="|",
    encoding="latin-1",
    header=None
)

# Movie ID and Title
movies = movies[[0, 1]]

movies.columns = ["movie_id", "title"]

# ==============================
# Create Genres Column
# ==============================

# For simplicity we will store genre placeholder
movies["genres"] = "Unknown"

# ==============================
# Merge Ratings + Movies
# ==============================

merged_df = pd.merge(ratings, movies, on="movie_id")

# Select required columns
processed_df = merged_df[[
    "user_id",
    "movie_id",
    "rating",
    "title",
    "genres"
]]

# ==============================
# Save Processed Dataset
# ==============================

processed_df.to_csv(
    "data/processed_movies.csv",
    index=False
)

print("✅ processed_movies.csv created successfully")