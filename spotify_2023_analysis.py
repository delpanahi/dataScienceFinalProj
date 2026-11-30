# Delara Panahi and Ellie Storms
# DS241 Final Project: Is danceability associated with Spotify stream counts?
# AI-use note: code structure and debugging help from Claude (acknowledge in report).

# Imports and settings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

SEED = 241
np.random.seed(SEED)
DATA = "spotify-2023.csv"

#1. LOAD AND CLEAN
df = pd.read_csv(DATA, encoding="cp1252")
print("Raw shape:", df.shape)

# Rename awkward columns
df = df.rename(columns={"artist(s)_name": "artists",
                        "danceability_%": "danceability",
                        "valence_%": "valence",
                        "energy_%": "energy",
                        "acousticness_%": "acousticness",
                        "instrumentalness_%": "instrumentalness",
                        "liveness_%": "liveness",
                        "speechiness_%": "speechiness"})

# Convert string columns to numeric. Commas are stripped; unparseable -> NaN.
# (In this file, one row has a corrupted 'streams' value: a row of audio-feature text.)
def to_num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False), errors="coerce")

for col in ["streams", "in_deezer_playlists", "in_shazam_charts"]:
    df[col] = to_num(df[col])

print("\nMissing values after conversion:")
print(df.isna().sum()[df.isna().sum() > 0])

# Decisions (document each in your report):
#  - Drop the row with the corrupted 'streams' value.
#  - Drop exact duplicate track+artist rows (keep first).
#  - Do NOT use in_shazam_charts (50 missing) or key (95 missing) as predictors,
#    which avoids dropping ~15% of the data or imputing.
n0 = len(df)
df = df.dropna(subset=["streams"])
print(f"Dropped {n0 - len(df)} row(s) with missing/corrupt streams")
n1 = len(df)
df = df.drop_duplicates(subset=["track_name", "artists"], keep="first")
print(f"Dropped {n1 - len(df)} duplicate track/artist row(s)")

# Feature construction
df["log_streams"] = np.log10(df["streams"])
df["track_age"] = 2023 - df["released_year"]
df["log_playlists"] = np.log10(df["in_spotify_playlists"] + 1)
print("Final sample size:", len(df))

# 2. EDA
print(df[["streams", "danceability", "track_age", "artist_count"]].describe())

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(df["streams"], bins=40, ax=ax[0]); ax[0].set_title("Streams (raw): heavily right-skewed")
sns.histplot(df["log_streams"], bins=40, ax=ax[1]); ax[1].set_title("log10(Streams): closer to symmetric")
sns.histplot(df["danceability"], bins=30, ax=ax[2]); ax[2].set_title("Danceability (%)")
ax[0].set_xlabel("Streams"); ax[1].set_xlabel("log10(streams)"); ax[2].set_xlabel("Danceability (%)")
plt.tight_layout(); plt.savefig("fig1_distributions.png", dpi=200); plt.show()

plt.figure(figsize=(6, 4.5))
sns.regplot(data=df, x="danceability", y="log_streams",
            scatter_kws={"alpha": 0.4, "s": 15}, line_kws={"color": "red"})
plt.xlabel("Danceability (%)"); plt.ylabel("log10(streams)")
plt.title("Danceability vs. streams")
plt.tight_layout(); plt.savefig("fig2_scatter.png", dpi=200); plt.show()

num_cols = ["log_streams", "danceability", "valence", "energy", "acousticness",
            "instrumentalness", "liveness", "speechiness", "bpm",
            "track_age", "artist_count", "log_playlists"]
plt.figure(figsize=(9, 7))
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix")
plt.tight_layout(); plt.savefig("fig3_heatmap.png", dpi=200); plt.show()

# 3. CORRELATION
r, p = stats.pearsonr(df["danceability"], df["log_streams"])
rho, p_s = stats.spearmanr(df["danceability"], df["log_streams"])
print(f"Pearson r = {r:.3f} (p = {p:.3g})")
print(f"Spearman rho = {rho:.3f} (p = {p_s:.3g})")

# 4. REGRESSION (full-sample, for inference: coefficients, CIs)
# Model A: simple
XA = sm.add_constant(df[["danceability"]])
mA = sm.OLS(df["log_streams"], XA).fit()
print(mA.summary())

# Model B: controls that plausibly confound (older songs, collabs, other audio features).
# Playlist counts are left out here because they may be a MEDIATOR
# (danceability -> playlisting -> streams). Model C adds them as a check.
controls = ["track_age", "artist_count", "energy", "valence", "acousticness",
            "instrumentalness", "liveness", "speechiness", "bpm"]
XB = sm.add_constant(df[["danceability"] + controls])
mB = sm.OLS(df["log_streams"], XB).fit()
print(mB.summary())
print("\nDanceability coefficient (Model B):", round(mB.params["danceability"], 4))
print("95% CI:", mB.conf_int().loc["danceability"].round(4).tolist())

# Residual diagnostics for Model B
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(mB.fittedvalues, mB.resid, alpha=0.4, s=12)
ax[0].axhline(0, color="red"); ax[0].set_xlabel("Fitted"); ax[0].set_ylabel("Residual")
ax[0].set_title("Residuals vs. fitted")
sm.qqplot(mB.resid, line="45", fit=True, ax=ax[1]); ax[1].set_title("Q-Q plot of residuals")
plt.tight_layout(); plt.savefig("fig4_diagnostics.png", dpi=200); plt.show()

# 5. PREDICTIVE EVALUATION (train/test split + cross-validation)
feats_B = ["danceability"] + controls
X, y = df[feats_B], df["log_streams"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)

for name, cols in [("Danceability only", ["danceability"]), ("Danceability + controls", feats_B)]:
    lr = LinearRegression().fit(Xtr[cols], ytr)
    pred = lr.predict(Xte[cols])
    cv = cross_val_score(LinearRegression(), X[cols], y, cv=5, scoring="r2")
    print(f"{name}: test R2 = {r2_score(yte, pred):.3f}, "
          f"test RMSE = {np.sqrt(mean_squared_error(yte, pred)):.3f}, "
          f"5-fold CV R2 = {cv.mean():.3f} +/- {cv.std():.3f}")

# 6. SENSITIVITY CHECK (pick ONE for the report; this runs two to choose from)
# (a) Add playlist presence (possible mediator): does danceability's coefficient change?
XC = sm.add_constant(df[feats_B + ["log_playlists"]])
mC = sm.OLS(df["log_streams"], XC).fit()
print("\n(a) With log_playlists: danceability coef =", round(mC.params["danceability"], 4),
      "CI", mC.conf_int().loc["danceability"].round(4).tolist(), "| R2 =", round(mC.rsquared, 3))

# (b) Remove outliers (streams outside 1.5*IQR on log scale)
q1, q3 = df["log_streams"].quantile([0.25, 0.75])
iqr = q3 - q1
keep = df["log_streams"].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
mD = sm.OLS(df.loc[keep, "log_streams"], sm.add_constant(df.loc[keep, feats_B])).fit()
print(f"(b) Without outliers (n={keep.sum()}): danceability coef =",
      round(mD.params["danceability"], 4), "CI", mD.conf_int().loc["danceability"].round(4).tolist())

# 7. OPTIONAL BONUS: compare with a random forest on the SAME split
from sklearn.ensemble import RandomForestRegressor
rf = RandomForestRegressor(n_estimators=300, max_depth=6, random_state=SEED).fit(Xtr, ytr)
print("\nRandom forest test R2:", round(r2_score(yte, rf.predict(Xte)), 3))
print(pd.Series(rf.feature_importances_, index=feats_B).sort_values(ascending=False).round(3))


# SENSITIVITY CHECK: regression with and without outliers
import numpy as np
import statsmodels.formula.api as smf

# Assumes df already has: danceability, log_streams
# (if not: df["danceability"] = df["danceability_%"]; df["log_streams"] = np.log10(df["streams"]))

# Original model
model_full = smf.ols("log_streams ~ danceability", data=df).fit()

# Remove outliers: keep streams within 1.5 * IQR of the log_streams quartiles
q1, q3 = df["log_streams"].quantile([0.25, 0.75])
iqr = q3 - q1
df_trim = df[(df["log_streams"] >= q1 - 1.5 * iqr) &
             (df["log_streams"] <= q3 + 1.5 * iqr)]

model_trim = smf.ols("log_streams ~ danceability", data=df_trim).fit()

# Compare
for name, m in [("All tracks", model_full), ("Outliers removed", model_trim)]:
    lo, hi = m.conf_int().loc["danceability"]
    print(f"{name}: n={int(m.nobs)}, coef={m.params['danceability']:.4f}, "
          f"p={m.pvalues['danceability']:.3f}, 95% CI [{lo:.4f}, {hi:.4f}]")