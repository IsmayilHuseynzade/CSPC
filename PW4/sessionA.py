import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

os.makedirs("results", exist_ok=True)
K, MAX_DEPTH = 7, 5

# A2: Clean and look
df = pd.read_csv("data/concrete.csv")
print("Duplicates:", df.duplicated().sum(), "\nMissing:\n", df.isna().sum())
df = df.drop_duplicates().reset_index(drop=True)
X, y = df.drop(columns="strength"), df["strength"]
print(df.describe())
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
df.plot.scatter("cement", "strength", ax=ax1, alpha=0.5, xlabel="Cement (kg/m³)", ylabel="Strength (MPa)", title="Strength vs Cement")
df.plot.scatter("age", "strength", ax=ax2, alpha=0.5, color="orange", xlabel="Age (days)", ylabel="Strength (MPa)", title="Strength vs Age")
fig.savefig("results/A2_strength_vs_cement_age.png", bbox_inches="tight")

# A3 & A4: Split and linear regression
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
lr = LinearRegression().fit(X_train, y_train)
print("Split:", len(X_train), len(X_test), "| Intercept:", round(lr.intercept_, 4), "\nCoefs:\n", pd.Series(lr.coef_, index=X.columns))
y_tr, y_te = lr.predict(X_train), lr.predict(X_test)
r2_tr = r2_score(y_train, y_tr)
print(f"Linear: trRMSE={np.sqrt(mean_squared_error(y_train, y_tr)):.3f} teRMSE={np.sqrt(mean_squared_error(y_test, y_te)):.3f} MAE={mean_absolute_error(y_test, y_te):.3f} trR2={r2_tr:.4f} adjR2={1-(1-r2_tr)*(len(X_train)-1)/(len(X_train)-X_train.shape[1]-1):.4f} teR2={r2_score(y_test, y_te):.4f}")
fig, ax = plt.subplots()
ax.scatter(X_test["age"], y_test - y_te, alpha=0.6)
ax.axhline(0, color="red", linestyle="--")
ax.set(xscale="log", xlabel="Age (days)", ylabel="Residual (MPa)", title="Test Residuals vs Age")
fig.savefig("results/A4_residuals_vs_age.png", bbox_inches="tight")

# A5: Polynomial regression
for d in [1, 2, 3, 4]:
    poly = make_pipeline(PolynomialFeatures(degree=d, include_bias=False), StandardScaler(), LinearRegression()).fit(X_train, y_train)
    p, tr_p, te_p = poly[0].n_output_features_, poly.predict(X_train), poly.predict(X_test)
    r2_d = r2_score(y_train, tr_p)
    print(f"Poly d={d} p={p:3d}: trRMSE={np.sqrt(mean_squared_error(y_train, tr_p)):.3f} teRMSE={np.sqrt(mean_squared_error(y_test, te_p)):.3f} trR2={r2_d:.4f} adjR2={1-(1-r2_d)*(len(X_train)-1)/(len(X_train)-p-1):.4f} teR2={r2_score(y_test, te_p):.4f}")

# A6: Classification — KNN and decision tree
y_class = (df["strength"] >= 40).astype(int)
print("Class proportions:\n", y_class.value_counts(normalize=True))
Xc_train, Xc_test, c_train, c_test = train_test_split(X, y_class, test_size=0.2, random_state=42, stratify=y_class)
ks, k_tr, k_te = [1, 3, 5, 7, 15, 25, 51, 101], [], []
for k in ks:
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)).fit(Xc_train, c_train)
    k_tr.append(m.score(Xc_train, c_train))
    k_te.append(m.score(Xc_test, c_test))
    if k == K: knn = m
print("KNN:", list(zip(ks, np.round(k_tr, 4), np.round(k_te, 4))))
pd.DataFrame({"Train": k_tr, "Test": k_te}, index=ks).plot(logx=True, marker="o", xlabel="K", ylabel="Accuracy", title="KNN Accuracy vs K")
plt.savefig("results/A6_knn_sweep.png", bbox_inches="tight")
print(f"K={K}: scaled={knn.score(Xc_test, c_test):.4f}, unscaled={KNeighborsClassifier(n_neighbors=K).fit(Xc_train, c_train).score(Xc_test, c_test):.4f}")
splits = []
for rs in range(5):
    Xtr, Xte, ctr, cte = train_test_split(X, y_class, test_size=0.2, random_state=rs, stratify=y_class)
    splits.append(make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K)).fit(Xtr, ctr).score(Xte, cte))
print("5 splits:", np.round(splits, 4), "spread:", round(max(splits) - min(splits), 4))
depths, t_tr, t_te = [1, 2, 3, 4, 5, 6, 8, None], [], []
for d in depths:
    t = DecisionTreeClassifier(criterion="entropy", max_depth=d, min_samples_leaf=1, random_state=0).fit(Xc_train, c_train)
    t_tr.append(t.score(Xc_train, c_train))
    t_te.append(t.score(Xc_test, c_test))
    print(f"Tree d={str(d):4s} leaves={t.get_n_leaves():2d} train={t_tr[-1]:.4f} test={t_te[-1]:.4f}")
    if d == MAX_DEPTH: tree = t
pd.DataFrame({"Train": t_tr, "Test": t_te}, index=[str(d) for d in depths]).plot(marker="o", xlabel="max_depth", ylabel="Accuracy", title="Decision Tree Accuracy vs Depth")
plt.savefig("results/A6_tree_depth_sweep.png", bbox_inches="tight")
print(export_text(tree, feature_names=list(X.columns), max_depth=2))

# A7: Metrics and thresholds
proba, rows = tree.predict_proba(Xc_test)[:, 1], []
for name, pr in [(f"KNN(K={K}, t=0.5)", knn.predict(Xc_test))] + [(f"Tree(d={MAX_DEPTH}, t={th})", (proba >= th).astype(int)) for th in [0.3, 0.5, 0.7, 0.9]]:
    tn, fp, fn, tp = confusion_matrix(c_test, pr).ravel()
    rows.append({"model": name, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "accuracy": accuracy_score(c_test, pr), "precision": precision_score(c_test, pr), "recall": recall_score(c_test, pr), "F1": f1_score(c_test, pr)})
metrics = pd.DataFrame(rows)
print(metrics.round(4))
metrics.to_csv("results/A_metrics.csv", index=False)

# A8 & Bonus: Feature importance and physics features
std_lr = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
p_knn = permutation_importance(knn, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0)
p_tree = permutation_importance(tree, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0)
imp = pd.DataFrame({"raw": lr.coef_, "std": std_lr[-1].coef_, "tree": tree.feature_importances_, "perm_knn": p_knn.importances_mean, "perm_tree": p_tree.importances_mean}, index=X.columns)
print(imp.round(4))
imp[["std", "tree", "perm_knn"]].plot.barh(subplots=True, layout=(1, 3), figsize=(12, 4), sharex=False, sharey=True, legend=False)
plt.savefig("results/A8_feature_importance.png", bbox_inches="tight")
X_tr1, X_te1 = X_train.assign(age=np.log(X_train["age"])), X_test.assign(age=np.log(X_test["age"]))
X_tr2, X_te2 = X_tr1.assign(water=X_tr1["water"] / (X_tr1["cement"] + X_tr1["slag"] + X_tr1["ash"])), X_te1.assign(water=X_te1["water"] / (X_te1["cement"] + X_te1["slag"] + X_te1["ash"]))
print("Bonus R2 -> log(age):", round(r2_score(y_test, LinearRegression().fit(X_tr1, y_train).predict(X_te1)), 4), "| log(age)+w/b:", round(r2_score(y_test, LinearRegression().fit(X_tr2, y_train).predict(X_te2)), 4))
