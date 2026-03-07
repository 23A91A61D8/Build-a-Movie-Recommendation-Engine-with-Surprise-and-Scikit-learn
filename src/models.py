import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

# Load processed dataset
df = pd.read_csv("data/processed_movies.csv")

# Create output folder if not exists
import os
os.makedirs("output", exist_ok=True)

# ===============================
# Create User-Item Matrix
# ===============================

user_item_matrix = df.pivot_table(
    index="user_id",
    columns="movie_id",
    values="rating"
).fillna(0)

# ===============================
# USER-BASED COLLABORATIVE FILTERING
# ===============================

user_similarity = cosine_similarity(user_item_matrix)

user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_item_matrix.index,
    columns=user_item_matrix.index
)

target_user = 1

similar_users = user_similarity_df[target_user].sort_values(ascending=False)[1:6]

recommended_scores = {}

for sim_user, score in similar_users.items():
    sim_user_ratings = user_item_matrix.loc[sim_user]

    for movie, rating in sim_user_ratings.items():
        if user_item_matrix.loc[target_user, movie] == 0 and rating > 0:
            recommended_scores[movie] = recommended_scores.get(movie, 0) + score * rating

recommendations = sorted(
    recommended_scores.items(),
    key=lambda x: x[1],
    reverse=True
)[:10]

movies = df[["movie_id", "title"]].drop_duplicates()

user_cf_results = []

for movie_id, score in recommendations:
    title = movies[movies.movie_id == movie_id].title.values[0]

    user_cf_results.append({
        "movie_id": movie_id,
        "title": title,
        "estimated_rating": round(score, 2)
    })

pd.DataFrame(user_cf_results).to_csv(
    "output/user_based_recommendations.csv",
    index=False
)

print("User-based recommendations saved")

# ===============================
# MATRIX FACTORIZATION (SVD)
# ===============================

svd = TruncatedSVD(n_components=20)

matrix_reduced = svd.fit_transform(user_item_matrix)

matrix_reconstructed = np.dot(matrix_reduced, svd.components_)

predicted_ratings = pd.DataFrame(
    matrix_reconstructed,
    index=user_item_matrix.index,
    columns=user_item_matrix.columns
)

svd_user_predictions = predicted_ratings.loc[target_user]

svd_recommendations = svd_user_predictions.sort_values(ascending=False).head(10)

svd_results = []

for movie_id, rating in svd_recommendations.items():
    title = movies[movies.movie_id == movie_id].title.values[0]

    svd_results.append({
        "movie_id": movie_id,
        "title": title,
        "estimated_rating": round(rating, 2)
    })

pd.DataFrame(svd_results).to_csv(
    "output/svd_recommendations.csv",
    index=False
)

print("SVD recommendations saved")

# ===============================
# CONTENT-BASED FILTERING
# ===============================

from sklearn.feature_extraction.text import TfidfVectorizer

movies_genre = df[["movie_id", "title", "genres"]].drop_duplicates()

tfidf = TfidfVectorizer()

tfidf_matrix = tfidf.fit_transform(movies_genre["genres"])

similarity = cosine_similarity(tfidf_matrix)

similarity_df = pd.DataFrame(similarity)

movie_index = 0

similar_movies = similarity_df[movie_index].sort_values(ascending=False)[1:11]

content_results = []

for idx, score in similar_movies.items():

    movie_id = movies_genre.iloc[idx]["movie_id"]
    title = movies_genre.iloc[idx]["title"]

    content_results.append({
        "movie_id": movie_id,
        "title": title,
        "similarity_score": round(score, 2)
    })

pd.DataFrame(content_results).to_csv(
    "output/content_based_recommendations.csv",
    index=False
)

print("Content-based recommendations saved")



# ===============================
# ITEM-BASED COLLABORATIVE FILTERING
# ===============================

item_similarity = cosine_similarity(user_item_matrix.T)

item_similarity_df = pd.DataFrame(
    item_similarity,
    index=user_item_matrix.columns,
    columns=user_item_matrix.columns
)

target_user_ratings = user_item_matrix.loc[target_user]

item_scores = {}

for movie_id, rating in target_user_ratings.items():

    if rating > 0:

        similar_movies = item_similarity_df[movie_id].sort_values(ascending=False)[1:6]

        for sim_movie, sim_score in similar_movies.items():

            if user_item_matrix.loc[target_user, sim_movie] == 0:

                item_scores[sim_movie] = item_scores.get(sim_movie, 0) + sim_score * rating

item_recommendations = sorted(
    item_scores.items(),
    key=lambda x: x[1],
    reverse=True
)[:10]

item_results = []

for movie_id, score in item_recommendations:

    title = movies[movies.movie_id == movie_id].title.values[0]

    item_results.append({
        "movie_id": movie_id,
        "title": title,
        "estimated_rating": round(score, 2)
    })

pd.DataFrame(item_results).to_csv(
    "output/item_based_recommendations.csv",
    index=False
)

print("Item-based recommendations saved")