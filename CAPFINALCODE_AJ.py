#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Dec 13 03:03:49 2025

@author: alicia
"""

import pandas as pd
import numpy as np
import random

# =========================================================
# STEP 0: SETUP & SEEDING
# =========================================================
# Requirement: seed RNG with NYU N-number before doing any random sampling
my_n_number = 17519035
random.seed(my_n_number)
np.random.seed(my_n_number)


# =========================================================
# STEP 1: PARSE RATINGS DATA (data.txt)
# =========================================================
# data.txt format:
# - Lines like "758:" indicate the movie ID
# - Following lines are "UserID,Rating,YYYY-MM-DD" until next "X:" line

data = []
current_movie_id = None

with open('data.txt', 'r') as f:
    for line in f:
        line = line.strip()

        # Movie header line
        if line.endswith(':'):
            current_movie_id = int(line[:-1])  # drop colon
            continue

        # Rating line: UserID, Rating, Date
        parts = line.split(',')
        user_id = int(parts[0])
        rating = int(parts[1])
        date = parts[2]

        data.append((current_movie_id, user_id, rating, date))

# Convert parsed tuples into a DataFrame
df = pd.DataFrame(data, columns=['MovieID', 'UserID', 'Rating', 'Date'])

# Memory optimization (dataset is big)
df['MovieID'] = df['MovieID'].astype('int16')
df['UserID']  = df['UserID'].astype('int32')
df['Rating']  = df['Rating'].astype('int8')
df['Date']    = pd.to_datetime(df['Date'])

# Debug sanity check (optional): verify parsing looks correct
print(df.head())


# =========================================================
# STEP 2: LOAD MOVIE TITLES (movieTitles.csv)
# =========================================================
# Note: Titles are mostly for extra credit / feature engineering, not necessary for baseline model
print("Loading movie titles...")

# ISO-8859-1 commonly works for older datasets with non-UTF8 characters
try:
    titles_df = pd.read_csv(
        'movieTitles.csv',
        encoding='ISO-8859-1',
        header=None,
        names=['MovieID', 'Year', 'Title']
    )
except Exception as e:
    # Fallback: try default encoding if needed
    print(f"Encoding error, trying default: {e}")
    titles_df = pd.read_csv('movieTitles.csv', header=None, names=['MovieID', 'Year', 'Title'])

# Debug check (optional): confirm titles loaded and columns look right
print(titles_df.head())


# =========================================================
# STEP 3: DATA SHAPE CHECK
# =========================================================
# Debug check: unique counts should be in the expected ballpark
num_movies = df['MovieID'].nunique()
num_users  = df['UserID'].nunique()

print(f"Unique Movies: {num_movies}")
print(f"Unique Users: {num_users}")


# =========================================================
# STEP 4: TRAIN / TEST SPLIT
# =========================================================
# Requirement: For each movie, hold out exactly ONE rating as test.
# Training contains all other ratings.

# 1) Sample 1 rating per movie -> test set
test_df = df.groupby('MovieID').sample(n=1, random_state=my_n_number)

# 2) Remaining ratings -> training set
train_df = df.drop(test_df.index)

# 3) A validation split in the training (for alpha sweep later)
val_df = train_df.groupby('MovieID').sample(n=1, random_state=my_n_number)
train_sub_df = train_df.drop(val_df.index)

assert len(val_df) + len(train_sub_df) == len(train_df)

# Debug checks (optional)
print(f"Test Set Shape: {test_df.shape}")
print(f"Train Set Shape: {train_df.shape}")
print(f"Validation Set Shape: {val_df.shape}")

# Safety check: ensure we didn't lose rows
assert len(test_df) + len(train_df) == len(df)


# =========================================================
# STEP 5: SPARSITY + BASELINES (DIAGNOSTICS)
# =========================================================
import scipy.sparse as sp

print("--- STARTING: SPARSITY / BASELINES ---")

# Sparsity diagnostic:
# Most users have NOT rated most movies -> matrix is extremely sparse
n_users = df['UserID'].nunique()
n_movies = df['MovieID'].nunique()
total_possible_ratings = n_users * n_movies
existing_ratings = len(train_df)

sparsity = 1 - (existing_ratings / total_possible_ratings)
print(f"Total Users: {n_users}")
print(f"Total Movies: {n_movies}")
print(f"Sparsity: {sparsity:.4%}")

# Baseline components (used for baseline prediction / fallbacks)
global_mean = train_df['Rating'].mean()
print(f"Global Average Rating: {global_mean:.4f}")

movie_means = train_df.groupby('MovieID')['Rating'].mean()
user_means  = train_df.groupby('UserID')['Rating'].mean()  # (not used in baseline, but useful reference)

# Build a sparse user-movie rating matrix (used for SVD experiment later on)
# Create mappings based on TRAIN ONLY (leakage avoidance)
user_ids = train_df['UserID'].unique()
user_to_index = {user: i for i, user in enumerate(user_ids)}

movie_ids = train_df['MovieID'].unique()
movie_to_index = {movie: i for i, movie in enumerate(movie_ids)}

# Map indices into train_df (internal matrix coordinates)
train_df['user_idx']  = train_df['UserID'].map(user_to_index)
train_df['movie_idx'] = train_df['MovieID'].map(movie_to_index)

# Sparse rating matrix where entries are ratings
sparse_train = sp.coo_matrix(
    (train_df['Rating'], (train_df['user_idx'], train_df['movie_idx'])),
    shape=(len(user_ids), len(movie_ids))
).tocsr()

print(f"Sparse rating matrix shape (users x movies): {sparse_train.shape}")


# =========================================================
# STEP 6: BASELINE MODEL (MOVIE AVERAGE)
# =========================================================
from sklearn.metrics import mean_squared_error
from math import sqrt

# Baseline: predict each test rating as the movie's average rating in training.
# If movie missing in training (unlikely given the split), fallback to global mean.
test_df['baseline_prediction'] = test_df['MovieID'].map(movie_means).fillna(global_mean)

baseline_rmse = sqrt(mean_squared_error(test_df['Rating'], test_df['baseline_prediction']))
print(f"Baseline RMSE (Movie Average): {baseline_rmse:.4f}")


# =========================================================
# STEP 7: RIDGE REGRESSION (USER + MOVIE ONE-HOT, WITH UNSEEN USER HANDLING)
# =========================================================
from sklearn.linear_model import Ridge

print("--- TRAINING RIDGE (USER + MOVIE DUMMIES) ---")

# IMPORTANT:
# Some users might only appear in test (rare but possible).
# Strategy: map unseen users to -1, then MASK OUT that user entry in design matrix
# so they contribute no user effect (prediction falls back to movie + intercept).

print("Creating indices & handling unseen users (masking)...")

# Build mappings from TRAIN ONLY (do not use test to create mappings)
unique_users = train_df['UserID'].unique()
unique_movies = train_df['MovieID'].unique()

user_to_index = {u: i for i, u in enumerate(unique_users)}
movie_to_index = {m: i for i, m in enumerate(unique_movies)}

# Map train indices (all valid)
train_df['user_idx']  = train_df['UserID'].map(user_to_index)
train_df['movie_idx'] = train_df['MovieID'].map(movie_to_index)

# Map test indices:
# - unseen user -> -1 (masked out later)
# - unseen movie should NOT happen with this split; if it does, something is wrong
test_df['user_idx']  = test_df['UserID'].map(user_to_index).fillna(-1).astype(int)
test_df['movie_idx'] = test_df['MovieID'].map(movie_to_index).fillna(-1).astype(int)

# Dimensions for the current mapping
n_users = len(unique_users)
n_movies = len(unique_movies)

# Optional strict safety check: movies in test should exist in training mapping
# (because we held out only 1 rating per movie)
assert (test_df['movie_idx'] >= 0).all(), "Movie in test not found in train mapping — split/mapping bug."


def create_sparse_design_matrix(df, n_users, n_movies):
    """
    Build sparse design matrix with one-hot user and movie features.
    Each row corresponds to one rating.
    - user feature index: 0..n_users-1
    - movie feature index: n_users..n_users+n_movies-1
    Masking behavior:
    - if user_idx == -1 (unseen user), we omit the user '1' entirely
    """
    print(f"Constructing MASKED design matrix for {len(df)} ratings...")
    n_samples = len(df)

    # Row indices repeat twice because each sample can contribute up to 2 ones (user + movie)
    rows = np.repeat(np.arange(n_samples), 2)

    # Grab raw indices
    user_cols = df['user_idx'].values
    movie_cols = df['movie_idx'].values

    # Interleave as [user0, movie0, user1, movie1, ...]
    raw_cols = np.column_stack((user_cols, movie_cols)).ravel()

    # Mask out invalid entries (e.g., unseen users marked as -1)
    valid_mask = (raw_cols != -1)

    final_rows = rows[valid_mask]
    final_cols = raw_cols[valid_mask]

    # Identify which entries are movies in the interleaved vector (odd positions)
    is_movie = np.tile([False, True], n_samples)
    is_movie_masked = is_movie[valid_mask]

    # Shift movie columns by n_users so user/movie features don't overlap
    final_cols[is_movie_masked] += n_users

    data = np.ones(len(final_cols))
    return sp.csr_matrix((data, (final_rows, final_cols)), shape=(n_samples, n_users + n_movies))


# Build ridge design matrices
# Use n_users/n_movies from the CURRENT mapping (unique_users/unique_movies), not old user_ids/movie_ids.
X_train = create_sparse_design_matrix(train_df, n_users, n_movies)
y_train = train_df['Rating']

X_test = create_sparse_design_matrix(test_df, n_users, n_movies)

print(f"Design matrix shape: {X_train.shape}")

# Train ridge (lsqr is good for large sparse matrices)
ridge = Ridge(alpha=10.0, fit_intercept=True, solver='lsqr')
ridge.fit(X_train, y_train)

# Predict and clip to valid rating range
test_df['ridge_prediction'] = ridge.predict(X_test).clip(1, 5)

ridge_rmse = sqrt(mean_squared_error(test_df['Rating'], test_df['ridge_prediction']))

print("------------------------------------------------")
print(f"1. Baseline RMSE: {baseline_rmse:.4f}")
print(f"2. Ridge RMSE:    {ridge_rmse:.4f}")
print("------------------------------------------------")

if ridge_rmse < baseline_rmse:
    print("SUCCESS: Ridge beat the baseline!")
else:
    print("Ridge did not improve. Consider adjusting alpha / features.")

# =========================================================
# STEP 8: EXPLORATORY MODEL (RESIDUALIZED TRUNCATED SVD)
# =========================================================
# A simple SVD. Factorize residuals after removing user/movie bias baseline.
from sklearn.decomposition import TruncatedSVD

print("--- TRAINING RESIDUALIZED SVD (BASELINE + LOW-RANK RESIDUALS) ---")

# Baseline from train (regularized biases) 
svd_global_mean = train_df['Rating'].mean()

svd_user_mean = train_df.groupby('UserID')['Rating'].mean()
svd_movie_mean = train_df.groupby('MovieID')['Rating'].mean()
svd_user_count = train_df.groupby('UserID')['Rating'].size()
svd_movie_count = train_df.groupby('MovieID')['Rating'].size()

svd_lam_u = 10.0
svd_lam_m = 10.0

svd_user_bias = (svd_user_mean - svd_global_mean) * (svd_user_count / (svd_user_count + svd_lam_u))
svd_movie_bias = (svd_movie_mean - svd_global_mean) * (svd_movie_count / (svd_movie_count + svd_lam_m))

def svd_baseline_pred(df_in):
    u = df_in['UserID'].map(svd_user_bias).fillna(0.0)
    m = df_in['MovieID'].map(svd_movie_bias).fillna(0.0)
    return svd_global_mean + u + m

# Build residual rating matrix
svd_user_ids = train_df['UserID'].unique()
svd_movie_ids = train_df['MovieID'].unique()
svd_user_to_index = {u: i for i, u in enumerate(svd_user_ids)}
svd_movie_to_index = {m: i for i, m in enumerate(svd_movie_ids)}

# Residual targets
train_resid = train_df['Rating'] - svd_baseline_pred(train_df)

# Sparse residual matrix users x movies
svd_rows = train_df['UserID'].map(svd_user_to_index).values
svd_cols = train_df['MovieID'].map(svd_movie_to_index).values

sparse_train_resid = sp.coo_matrix(
    (train_resid.values, (svd_rows, svd_cols)),
    shape=(len(svd_user_ids), len(svd_movie_ids))
).tocsr()

print("Residual sparse matrix shape (users x movies):", sparse_train_resid.shape)

# TruncatedSVD on residual matrix 
n_factors = 15
svd = TruncatedSVD(n_components=n_factors, random_state=my_n_number)

svd_user_factors = svd.fit_transform(sparse_train_resid)    # users x k
svd_movie_factors = svd.components_                         # k x movies

# Predict test: baseline + low-rank residual 
svd_predictions = []

for _, row in test_df.iterrows():
    uid = row['UserID']
    mid = row['MovieID']

    # Baseline always available (bias maps default to 0 when missing)
    base = svd_global_mean + svd_user_bias.get(uid, 0.0) + svd_movie_bias.get(mid, 0.0)

    # Low-rank residual only if both user & movie exist in TRAIN mappings
    if (uid in svd_user_to_index) and (mid in svd_movie_to_index):
        u_idx = svd_user_to_index[uid]
        m_idx = svd_movie_to_index[mid]
        resid_hat = np.dot(svd_user_factors[u_idx], svd_movie_factors[:, m_idx])
        pred = base + resid_hat
    else:
        pred = base

    # clip to valid rating range
    pred = min(5, max(1, pred))
    svd_predictions.append(pred)

test_df['svd_prediction'] = svd_predictions
svd_rmse = sqrt(mean_squared_error(test_df['Rating'], test_df['svd_prediction']))

print("Residualized SVD RMSE:", format(svd_rmse, ".4f"))
print("Improvement over Baseline:", format(baseline_rmse - svd_rmse, ".4f"))

if svd_rmse < baseline_rmse:
    print("Residualized SVD beat the baseline.")
else:
    print("Residualized SVD underperformed vs baseline.")



# =========================================================
# STEP 9: RIDGE HYPERPARAMETER TUNING (ALPHA)
# =========================================================
print("--- OPTIMIZING RIDGE (ALPHA SWEEP ON VALIDATION SET) ---")

alphas = [1.0, 5.0, 10.0, 20.0, 50.0]
results = {}

# ---------------------------------------------------------
# Build mappings FROM TRAIN_SUB ONLY
# ---------------------------------------------------------
unique_users = train_sub_df['UserID'].unique()
unique_movies = train_sub_df['MovieID'].unique()

user_to_index = {u: i for i, u in enumerate(unique_users)}
movie_to_index = {m: i for i, m in enumerate(unique_movies)}

n_users = len(unique_users)
n_movies = len(unique_movies)

# Copy to avoid mutating original dfs
train_sub = train_sub_df.copy()
val = val_df.copy()

# Map indices (unseen users → -1)
train_sub['user_idx']  = train_sub['UserID'].map(user_to_index)
train_sub['movie_idx'] = train_sub['MovieID'].map(movie_to_index)

val['user_idx']  = val['UserID'].map(user_to_index).fillna(-1).astype(int)
val['movie_idx'] = val['MovieID'].map(movie_to_index).fillna(-1).astype(int)

# Safety: drop val rows whose movie vanished (rare edge case)
val = val[val['movie_idx'] >= 0].copy()

# ---------------------------------------------------------
# Build design matrices
# ---------------------------------------------------------
X_train_sub = create_sparse_design_matrix(train_sub, n_users, n_movies)
y_train_sub = train_sub['Rating']

X_val = create_sparse_design_matrix(val, n_users, n_movies)
y_val = val['Rating']

# ---------------------------------------------------------
# Alpha sweep (VALIDATION ONLY)
# ---------------------------------------------------------
for a in alphas:
    model = Ridge(alpha=a, fit_intercept=True, solver='lsqr')
    model.fit(X_train_sub, y_train_sub)

    preds = model.predict(X_val).clip(1, 5)
    rmse = sqrt(mean_squared_error(y_val, preds))

    results[a] = rmse
    print("Alpha {} -> Val RMSE {}".format(a, format(rmse, ".4f")))

best_alpha = min(results, key=results.get)

print("----------------------------------------")
print("Best alpha (validation):", best_alpha)
print("Best Val RMSE:", format(results[best_alpha], ".4f"))
print("----------------------------------------")


# RERUN RIDGE WITH BEST ALPHA
ridge_bestalpha = Ridge(alpha=5.0, fit_intercept=True, solver='lsqr')
ridge_bestalpha.fit(X_train, y_train)

# Predict and clip to valid rating range
test_df['ridge_prediction_bestalpha'] = ridge_bestalpha.predict(X_test).clip(1, 5)

ridge_rmse_bestalpha = sqrt(mean_squared_error(test_df['Rating'], test_df['ridge_prediction_bestalpha']))

print("------------------------------------------------")
print(f"Best Alpha Ridge RMSE:    {ridge_rmse_bestalpha:.4f}")
print("------------------------------------------------")


# =========================================================
# STEP 10: RESIDUAL-BASELINE RIDGE
# =========================================================

alpha_used = 5.0

# ----- Baseline from TRAIN ONLY -----
global_mean = train_df['Rating'].mean()

user_mean = train_df.groupby('UserID')['Rating'].mean()
movie_mean = train_df.groupby('MovieID')['Rating'].mean()

user_count = train_df.groupby('UserID')['Rating'].size()
movie_count = train_df.groupby('MovieID')['Rating'].size()

lam_u = 10.0
lam_m = 10.0

user_bias = (user_mean - global_mean) * (user_count / (user_count + lam_u))
movie_bias = (movie_mean - global_mean) * (movie_count / (movie_count + lam_m))

def baseline_pred(df_in):
    u = df_in['UserID'].map(user_bias).fillna(0.0)
    m = df_in['MovieID'].map(movie_bias).fillna(0.0)
    return global_mean + u + m

# ----- Residual target on train -----
train_base = baseline_pred(train_df)
y_train_resid = train_df['Rating'] - train_base

# ----- Fit ridge on residuals (reuse X_train / X_test) -----
ridge_resid = Ridge(alpha=alpha_used, fit_intercept=True, solver='lsqr')
ridge_resid.fit(X_train, y_train_resid)

# ----- Predict final ratings = baseline(test) + residual_pred -----
test_base = baseline_pred(test_df)
resid_pred_test = ridge_resid.predict(X_test)

final_pred = (test_base + resid_pred_test).clip(1, 5)
rmse_resid = sqrt(mean_squared_error(test_df['Rating'], final_pred))

print("----------------------------------------")
print("Residual-baseline Ridge RMSE:", format(rmse_resid, ".4f"))
print("----------------------------------------")



# =========================================================
# STEP 11: FEATURE ENGINEERING (YEAR, MONTH, POPULARITY)
# =========================================================
# Goal: test whether metadata/temporal proxies provide incremental signal beyond user/movie effects.
# In many recommender-style problems, these features may not help much; still worth testing once.

import scipy.sparse as sp
from sklearn.preprocessing import StandardScaler

# --- Debug/inspection block ---
# Purpose: confirm movieTitles.csv structure + find potential header/dirty rows.
raw_titles = pd.read_csv(
    'movieTitles.csv',
    header=None,
    dtype=str,
    names=['RawID', 'RawYear', 'RawTitle'],
    encoding='ISO-8859-1'
)

print(f"Total Rows Loaded (raw): {len(raw_titles)}")
print("\nFirst 5 Rows (raw):")
print(raw_titles.head())

numeric_check = pd.to_numeric(raw_titles['RawID'], errors='coerce')
bad_rows = raw_titles[numeric_check.isna()]

print(f"\nNumber of 'Bad' Rows (Non-Numeric IDs): {len(bad_rows)}")
if len(bad_rows) > 0:
    print("First 5 problematic rows (debug):")
    print(bad_rows.head())
    print("\nLikely cause: header row or malformed lines.")
else:
    print("No non-numeric IDs found. Good.")

print("\nMain DF dtypes check (debug):")
print(train_df[['MovieID']].dtypes)

# --- Manual parsing (robust to commas in titles) ---
print("--- MANUALLY PARSING MOVIE TITLES (ROBUST) ---")

clean_data = []
with open('movieTitles.csv', 'r', encoding='ISO-8859-1') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue

        # Split into exactly 3 fields: ID, Year, Title (Title may contain commas)
        parts = line.split(',', 2)
        if len(parts) == 3:
            clean_data.append(parts)

titles_clean = pd.DataFrame(clean_data, columns=['MovieID', 'Year', 'Title'])

titles_clean['MovieID'] = pd.to_numeric(titles_clean['MovieID'], errors='coerce')
titles_clean['Year']    = pd.to_numeric(titles_clean['Year'], errors='coerce')

titles_clean = titles_clean.dropna(subset=['MovieID'])
titles_clean['MovieID'] = titles_clean['MovieID'].astype(int)

print(f"Success! Loaded {len(titles_clean)} movies.")
print(titles_clean.head())

print("--- ADDING EXTRA FEATURES ---")

# Merge titles onto train/test while preserving row order (critical for correct hstack later)
train_feat = train_df.reset_index().rename(columns={'index':'orig_row'}).merge(titles_clean, on='MovieID', how='left')
test_feat  = test_df.reset_index().rename(columns={'index':'orig_row'}).merge(titles_clean, on='MovieID', how='left')

train_feat = train_feat.sort_values('orig_row')
test_feat  = test_feat.sort_values('orig_row')

# Fill missing Year after merge with median years
# create missing indicator
train_feat['Year_missing'] = train_feat['Year'].isna().astype(int)
test_feat['Year_missing']  = test_feat['Year'].isna().astype(int)

# compute median from TRAIN ONLY
train_median_year = train_feat['Year'].median()

# impute
train_feat['Year'] = train_feat['Year'].fillna(train_median_year)
test_feat['Year']  = test_feat['Year'].fillna(train_median_year)


# Month from rating date (simple seasonality proxy)
train_feat['Date'] = pd.to_datetime(train_feat['Date'], errors='coerce')
test_feat['Date']  = pd.to_datetime(test_feat['Date'], errors='coerce')

train_feat['Month'] = train_feat['Date'].dt.month.fillna(1.0)
test_feat['Month']  = test_feat['Date'].dt.month.fillna(1.0)

# Movie popularity proxy = number of ratings in training
movie_counts = train_feat['MovieID'].value_counts().to_dict()
train_feat['Popularity'] = train_feat['MovieID'].map(movie_counts).fillna(1)
test_feat['Popularity']  = test_feat['MovieID'].map(movie_counts).fillna(1)

train_feat['LogPop'] = np.log1p(train_feat['Popularity'])
test_feat['LogPop']  = np.log1p(test_feat['Popularity'])

# Scale numeric features for ridge stability
scaler = StandardScaler()
feat_cols = ['Year', 'Month', 'LogPop']

X_train_extra = scaler.fit_transform(train_feat[feat_cols])
X_test_extra  = scaler.transform(test_feat[feat_cols])

X_train_extra_sparse = sp.csr_matrix(X_train_extra)
X_test_extra_sparse  = sp.csr_matrix(X_test_extra)

print("Extra features ready.")


# =========================================================
# STEP 12: FINAL MODEL (RIDGE + EXTRA FEATURES + BEST ALPHA)
# =========================================================
from scipy.sparse import hstack

print("--- TRAINING FINAL RIDGE MODEL (WITH FEATURES) ---")

X_train_final = hstack([X_train, X_train_extra_sparse])
X_test_final  = hstack([X_test,  X_test_extra_sparse])

final_model = Ridge(alpha=5.0, fit_intercept=True, solver='lsqr')
final_model.fit(X_train_final, y_train)

preds = final_model.predict(X_test_final).clip(1, 5)
final_rmse = sqrt(mean_squared_error(test_df['Rating'], preds))

print(f"FINAL RMSE WITH FEATURES: {final_rmse:.4f}")



# =========================================================
# EXTRA CREDIT: "Everyone grades differently"
# User calibration: strict vs generous + narrow vs wide scale
# =========================================================

import matplotlib.pyplot as plt

print("\n--- EXTRA CREDIT: USER CALIBRATION (STRICT vs GENEROUS) ---")

# Per-user stats
global_mean = train_df["Rating"].mean()

user_stats = (
    train_df.groupby("UserID")["Rating"]
    .agg(user_mean="mean", user_std="std", user_count="size")
    .reset_index()
)

# std can be NaN for users with 1 rating; replace with 0 for clarity
user_stats["user_std"] = user_stats["user_std"].fillna(0.0)

# "strictness" (positive = more generous than average; negative = stricter)
user_stats["strictness"] = user_stats["user_mean"] - global_mean

# ----- 2) Summary numbers (meaningful, report-friendly) -----
q = user_stats["user_mean"].quantile([0.10, 0.25, 0.50, 0.75, 0.90]).to_dict()
q_std = user_stats["user_std"].quantile([0.10, 0.50, 0.90]).to_dict()

print("Global mean rating (train):", format(global_mean, ".4f"))
print("\nUser mean rating percentiles:")
print("10th:", format(q[0.10], ".3f"),
      "25th:", format(q[0.25], ".3f"),
      "50th:", format(q[0.50], ".3f"),
      "75th:", format(q[0.75], ".3f"),
      "90th:", format(q[0.90], ".3f"))

print("\nUser rating std (within-user variability) percentiles:")
print("10th:", format(q_std[0.10], ".3f"),
      "50th:", format(q_std[0.50], ".3f"),
      "90th:", format(q_std[0.90], ".3f"))

# Identify a few "generous" and "strict" users (only among users with enough ratings)
min_ratings = 30
eligible = user_stats[user_stats["user_count"] >= min_ratings].copy()

top_generous = eligible.sort_values("strictness", ascending=False).head(5)
top_strict = eligible.sort_values("strictness", ascending=True).head(5)

print("\nMost GENEROUS users (mean - global mean), among users with >= " + str(min_ratings) + " ratings:")
print(top_generous[["UserID", "user_count", "user_mean", "user_std", "strictness"]].to_string(index=False))

print("\nMost STRICT users (mean - global mean), among users with >= " + str(min_ratings) + " ratings:")
print(top_strict[["UserID", "user_count", "user_mean", "user_std", "strictness"]].to_string(index=False))

# Histogram: distribution of user means (grading baseline)
plt.figure()
plt.hist(user_stats["user_mean"], bins=50)
plt.title("Distribution of User Mean Ratings (Train)")
plt.xlabel("User mean rating")
plt.ylabel("Number of users")
plt.axvline(global_mean, linestyle="--")
plt.show()

# Scatter: user_count vs user_mean (to show stability with more data)
plt.figure()
plt.scatter(user_stats["user_count"], user_stats["user_mean"], s=8, alpha=0.4)
plt.title("User Mean Rating vs Number of Ratings")
plt.xlabel("User rating count")
plt.ylabel("User mean rating")
plt.xscale("log")
plt.axhline(global_mean, linestyle="--")
plt.show()
