# Delara Panahi and Ellie Storms
# Data Science Final Project (Spotify 2023 Analysis)
# November 30, 2026

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Load the dataset
df = pd.read_csv(
    "spotify-2023.csv",
    parse_dance=["danceability_%"]
)