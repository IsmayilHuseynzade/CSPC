import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

os.makedirs("results", exist_ok=True)

# B1: Load and hide the labels
wine = load_wine(as_frame=True)
X = wine.data
cultivar = wine.target
print(wine.DESCR)
print(X.describe())

# B2: PCA on the raw data
pca_raw = PCA()
pca_raw.fit(X)
print("Raw PC1 variance:", pca_raw.explained_variance_ratio_[0])
print("Raw PC1 loadings:\n", pd.Series(pca_raw.components_[0], index=X.columns).sort_values(ascending=False))

# B3: Scale, then PCA again
scaler = StandardScaler()
Z = scaler.fit_transform(X)
print("Scaled means:", np.round(Z.mean(axis=0), 6), "\nScaled stds:", np.round(Z.std(axis=0), 6))
pca = PCA()
scores = pca.fit_transform(Z)
evr = pca.explained_variance_ratio_
cum = np.cumsum(evr)
print(pd.DataFrame({"PC": range(1, 14), "evr": evr, "cum": cum}).round(4))

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(range(1, 14), evr, label="Individual")
ax.plot(range(1, 14), cum, "o-", color="orange", label="Cumulative")
ax.axhline(0.9, color="red", linestyle="--", label="90%")
ax.set(xlabel="Principal Component", ylabel="Explained Variance Ratio", title="Scaled Wine PCA Scree Plot")
ax.legend()
fig.savefig("results/B3_scree_plot.png", bbox_inches="tight")

loadings = pd.DataFrame({"PC1": pca.components_[0], "PC2": pca.components_[1]}, index=X.columns)
print("PC1 & PC2 loadings:\n", loadings.sort_values("PC1", ascending=False).round(4))
fig, ax = plt.subplots(figsize=(6, 4.5))
ax.scatter(scores[:, 0], scores[:, 1])
ax.set(xlabel="PC1", ylabel="PC2", title="Wines in Scaled PC1-PC2 Plane")
fig.savefig("results/B3_pca_scatter_uncoloured.png", bbox_inches="tight")

# B4: K-Means
for rs in range(8):
    km_s = KMeans(n_clusters=3, init="k-means++", n_init=1, max_iter=300, random_state=rs).fit(Z)
    print(f"random_state={rs}: inertia={km_s.inertia_:.2f}")

ks = range(1, 11)
inertias = [KMeans(n_clusters=k, init="k-means++", n_init=10, max_iter=300, random_state=0).fit(Z).inertia_ for k in ks]
print("Elbow inertias:", list(zip(ks, np.round(inertias, 2))))
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(ks, inertias, "o-")
ax.set(xlabel="k", ylabel="Inertia", title="K-Means Elbow Curve")
fig.savefig("results/B4_elbow_curve.png", bbox_inches="tight")

# B5: What are the clusters?
km = KMeans(n_clusters=3, init="k-means++", n_init=10, max_iter=300, random_state=0).fit(Z)
print("Cluster sizes:", np.bincount(km.labels_))
centres = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=X.columns)
print("Cluster centres (real units):\n", centres.T.round(3))

fig, ax = plt.subplots(figsize=(6, 4.5))
ax.scatter(scores[:, 0], scores[:, 1], c=km.labels_)
ax.set(xlabel="PC1", ylabel="PC2", title="Wines Coloured by K-Means (k=3)")
fig.savefig("results/B5_pca_scatter_clusters.png", bbox_inches="tight")

# B6: The reveal
km_raw = KMeans(n_clusters=3, init="k-means++", n_init=10, max_iter=300, random_state=0).fit(X)
km_pc2 = KMeans(n_clusters=3, init="k-means++", n_init=10, max_iter=300, random_state=0).fit(scores[:, :2])
agreements = []
for name, labels in [("Scaled (all 13)", km.labels_), ("Raw unscaled", km_raw.labels_), ("Scaled PC1-PC2", km_pc2.labels_)]:
    table = pd.crosstab(cultivar, labels)
    score = table.max(axis=0).sum() / len(cultivar)
    print(f"\n{name} (agreement={score:.4f}):\n", table)
    agreements.append({"method": name, "agreement": round(score, 6)})
pd.DataFrame(agreements).to_csv("results/B_agreement.csv", index=False)

# Bonus: Supervised comparison
Xw_tr, Xw_te, yw_tr, yw_te = train_test_split(X, cultivar, test_size=0.25, random_state=42, stratify=cultivar)
m1 = make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(Xw_tr, yw_tr)
m2 = make_pipeline(StandardScaler(), PCA(n_components=2), KNeighborsClassifier(5)).fit(Xw_tr, yw_tr)
print(f"\nSupervised KNN(5) -> full={m1.score(Xw_te, yw_te):.4f}, PC1-PC2={m2.score(Xw_te, yw_te):.4f}")
