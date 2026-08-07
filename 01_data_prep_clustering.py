"""
Step 1 — Python: data simulation, preprocessing, hierarchical clustering.

This mimics a plausible exploratory step in a metabolic-phenotyping analysis:
we don't know the true subgroup structure in real data, but here we generate
data WITH a known ground truth so we can check whether Ward's method actually
recovers it, and how sensitive that recovery is to irrelevant ("noise") features.

Output: two CSVs consumed by the R visualization step.
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score
from pathlib import Path

RNG_SEED = 20260803
rng = np.random.default_rng(RNG_SEED)

# ---------------------------------------------------------------------------
# 1. Simulate three latent metabolic phenotypes with realistic correlation
#    structure among markers (glucose, insulin resistance, adiposity, lipids
#    all tend to move together). Cluster sizes equal for simplicity.
# ---------------------------------------------------------------------------
FEATURES = ["fasting_glucose", "homa_ir", "bmi", "trig_hdl_ratio", "waist_hip_ratio"]
N_PER_CLUSTER = 60

cluster_means = {
    1: np.array([88, 1.2, 23.0, 1.8, 0.82]),   # lower metabolic risk
    2: np.array([100, 2.5, 28.0, 3.0, 0.90]),  # intermediate
    3: np.array([118, 4.5, 33.0, 4.8, 0.98]),  # higher metabolic risk
}
sds = np.array([8.0, 0.8, 2.5, 0.7, 0.04])
corr = np.full((5, 5), 0.40)
np.fill_diagonal(corr, 1.0)
cov = np.outer(sds, sds) * corr

frames = []
for label, mean in cluster_means.items():
    X = rng.multivariate_normal(mean, cov, size=N_PER_CLUSTER)
    df = pd.DataFrame(X, columns=FEATURES)
    df["true_cluster"] = label
    frames.append(df)

data = pd.concat(frames, ignore_index=True)

# Two features carrying no cluster information — added AFTER the signal
# block so we can quantify how much irrelevant features degrade recovery.
data["noise_1"] = rng.normal(50, 10, size=len(data))
data["noise_2"] = rng.normal(0, 1, size=len(data))

# ---------------------------------------------------------------------------
# 2. Standardize. Euclidean-distance clustering is scale-dependent — bmi
#    (sd ~2.5) and waist_hip_ratio (sd ~0.04) are not comparable on raw
#    units, so skipping this step would let high-variance features dominate
#    the distance metric regardless of their actual discriminative value.
# ---------------------------------------------------------------------------
signal_cols = FEATURES
full_cols = FEATURES + ["noise_1", "noise_2"]

scaler_full = StandardScaler()
Z_full = scaler_full.fit_transform(data[full_cols])

scaler_signal = StandardScaler()
Z_signal = scaler_signal.fit_transform(data[signal_cols])

# ---------------------------------------------------------------------------
# 3. Ward's minimum-variance linkage, two scenarios: all 7 standardized
#    features vs. the 5 true signal features only.
#    NOTE: scipy's 'ward' method matches R's hclust(..., method = "ward.D2")
#    — NOT "ward.D" — when both operate on Euclidean distances. "ward.D" is
#    the older, technically incorrect Ward implementation still kept in R
#    for backward compatibility. This distinction matters for anyone trying
#    to reproduce scipy results in R.
# ---------------------------------------------------------------------------
def cluster_and_evaluate(Z, k_range=range(2, 8)):
    link = linkage(Z, method="ward")
    sil_scores = {k: silhouette_score(Z, fcluster(link, k, criterion="maxclust")) for k in k_range}
    labels_k3 = fcluster(link, 3, criterion="maxclust")
    return link, sil_scores, labels_k3

link_full, sil_full, labels_full_k3 = cluster_and_evaluate(Z_full)
link_signal, sil_signal, labels_signal_k3 = cluster_and_evaluate(Z_signal)

ari_full = adjusted_rand_score(data["true_cluster"], labels_full_k3)
ari_signal = adjusted_rand_score(data["true_cluster"], labels_signal_k3)

print(f"Adjusted Rand Index, 7 features (5 signal + 2 noise): {ari_full:.3f}")
print(f"Adjusted Rand Index, 5 signal features only:          {ari_signal:.3f}")
print("(ARI = 1.0 is perfect recovery of the true labels; ~0 is chance-level agreement.)")

# ---------------------------------------------------------------------------
# 4. PCA for 2D visualization only — NOT used for clustering itself, since
#    that would discard information before Ward's method sees it.
# ---------------------------------------------------------------------------
from sklearn.decomposition import PCA
pca = PCA(n_components=2, random_state=RNG_SEED)
pcs = pca.fit_transform(Z_full)
var_explained = pca.explained_variance_ratio_

# ---------------------------------------------------------------------------
# 5. Export for the R visualization step.
# ---------------------------------------------------------------------------
out_dir = Path("data")
out_dir.mkdir(exist_ok=True)

export = data.copy()
for i, col in enumerate(full_cols):
    export[f"z_{col}"] = Z_full[:, i]
export["pc1"] = pcs[:, 0]
export["pc2"] = pcs[:, 1]
export["cluster_full"] = labels_full_k3
export["cluster_signal_only"] = labels_signal_k3
export.to_csv(out_dir / "clustering_export.csv", index=False)

sil_rows = []
for k, s in sil_full.items():
    sil_rows.append({"k": k, "scenario": "5 signal + 2 noise", "silhouette": s})
for k, s in sil_signal.items():
    sil_rows.append({"k": k, "scenario": "5 signal only", "silhouette": s})
pd.DataFrame(sil_rows).to_csv(out_dir / "silhouette_export.csv", index=False)

print(f"\nExplained variance, PC1+PC2 (of 7 standardized features): {var_explained.sum():.1%}")
print(f"Wrote {out_dir/'clustering_export.csv'} ({len(export)} rows)")
print(f"Wrote {out_dir/'silhouette_export.csv'} ({len(sil_rows)} rows)")
