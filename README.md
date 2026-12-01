# CSPC - Computer Science for Physics and Chemistry
My coursework repository. Each practical is under PW/Lab /.

## Setup
Create the environment for a given lab:
conda env create -f PW/Lab\ /environment.yml
conda activate cspc

---

## PW1 - Lab A: Reproducible Foundations

What I built:

Speed comparison (loop vs NumPy):
 loop : 1.8410 s
 numpy : 0.0002 s
 speed-up: 11813.5 x faster




**Tests:** all passing? (yes / no)
yes

**Conclusion:**
Today i learned how to work with conda and how to use using git command like
push,branch,add.Also i wrote test using pytest and saw how much numpy is faster

## PW1 - Lab B: Data, Plotting, and Automation

Report:
 - Data Observation: The scatter plot of observerd data matches with the analytical decay law
 - Automation: I built snakemake file automates plotting process and rebuilds the figure only when the input data or script changes



## PW2 - Lab A: Motion from Tracking Data
Report:
- Mean Acceleration: I got -8.58 m/s²
- Noise Observation: The acceleration is extremely noisy because taking two derivatives    small  errors present in the original position data
- Integration Result:By integrating the  acceleration  back to position, I recovered  original position with a max difference of only 0.78 m

## PW2 - Lab B

 # Part 2: Three routes to a minimum
 - do the methods agree?:All methods found the minimum for f(x),but not for g(x). in g(x) success depended on algorithm and starting point
 - Did Newton land on a minimum or another stationary point?:
 when starting from  x=0 on g(x)  newton found a local maximum instead of a minimum
 - how did the starting point change the result?:Changing the starting point changed where the algorithms ended up. in hard function

# Part 5: Titration equivalence point
- by calculating the maximum slope  of the titration curve using `np.gradient`,  equivalence point was found to be at  50 mL


## PW3

# Session 1: Characterising the Data

1. Load the data with pandas
i loaded succesfully using pandas

2. The shape of each variable



age: The distribution is nearly symmetric and bell-shaped, peaking around the late 50s.

cholestorol:  distribution is left-skewed. the majority of patients are clustered in a normal to high range

Resting Blood Pressure: shows  slight right skew. most values are clustered around 120-140 , but  few patients has much higher

Thalach:   distribution left-skewed. 

3. Are they normally distributed?

Verdict: None of the four continuous variables (age, chol, trestbps, thalach) are normally distributed.

Reasoning: Visual inspection of the histograms reveals that chol, trestbps, and thalach are heavily skewed, while age has multiple peaks rather than a perfect bell curve. This visual evidence is confirmed numerically by the Shapiro-Wilk test, which returned a p-value < 0.05 for all four variables, indicating a statistically significant departure from normality.

## Session 2 Findings

Task 4 (Heart Rate): Used the Mann-Whitney U test due to non-normal data. Heart disease patients have a significantly lower max heart rate (Healthy mean: [Mean]±[SE], Disease mean: [Mean]±[SE], p=[p-val]).

Task 5 (Age Correlation): Used Spearman correlation. Age and max heart rate are negatively correlated; as age increases, max heart rate decreases (r=[r-val], p=[p-val]).

Tasks 6 & 7 (Chemical Mystery): Naively, [Chemical 1] seemed like the cause. However, after controlling for pollution_index (filtering for 40-60), [Chemical 2] is the actual cause. Its correlation remained strong at [r-val], while [Chemical 1] dropped to [r-val], showing it was just a confounding variable.

## PW4 summary
- Session A Data & Regression: I downloaded and cleaned the concrete dataset by removing duplicate entries so the same sample could not appear in both training and testing, then fitted a linear regression model whose residuals revealed a non-linear relationship with curing age.
- Session A Polynomial & Physics: I compared polynomial models of different degrees and picked degree 3 because degree 4 severely overfitted the training data, and I also showed that adding simple physics-based features improves a basic linear model without needing extra complexity.
- Session A Classification & Safety: I turned strength prediction into a 40 MPa pass/fail classification task using scaled KNN and a readable decision tree, and I raised the decision threshold to minimise dangerous false approvals of weak concrete.
- Session A Importance: I compared several feature-importance methods after standardising for different measurement units, confirming that cement and curing age drive predictions most while remembering that importance does not prove causation.
- Session B PCA: I ran PCA on the wine chemistry dataset without labels and saw that unscaled PCA was distorted by proline's huge numerical range, whereas scaling gave meaningful chemical axes separating phenolic richness and body/colour.
- Session B Clustering: I used K-Means with multiple random starts and the elbow method to identify three natural wine groups that closely matched the hidden grape varieties when scaled, unlike clustering on raw unscaled measurements.
- Automation: I automated the whole workflow with a four-rule Snakemake pipeline so one command reproduces every result and editing an analysis script only reruns what is needed, as detailed below.

##PW 4 detailed version for each punkt
# PW4 — Machine Learning (Supervised & Unsupervised)
- **A1/A2 — Variables, duplicates & why removing them matters:** I loaded the UCI concrete dataset containing seven ingredients, curing age, and compressive strength, verified there were no missing values, and removed duplicate rows because duplicates can split across training and testing and inflate scores through data leakage; I also noted that the inputs sit on very different numerical scales.
- **A4 — Linear fit & residual pattern:** I fitted a linear regression model and plotted its test residuals against age on a log scale, which showed a clear curved arch pattern—overpredicting young and very old concrete while underpredicting middle ages—indicating that a straight line misses the true non-linear curing behaviour.
- **A5 — Best polynomial degree & degree-4 failure:** I tested polynomial degrees from 1 to 4 and chose degree 3 for the best out-of-sample performance; at degree 4, generating hundreds of features for a modest training set caused severe overfitting and terrible test predictions, while training adjusted R² still rose and failed to warn about the collapse.
- **A6 (KNN) — Choice of K, scaling & 5-split spread:** I swept K on a scaled KNN pipeline and chose K=7 as the best balance between overfitting and underfitting, compared it with unscaled KNN, and repeated the model across five random splits—showing that tiny accuracy differences are just split noise, whereas very large K genuinely underfits.
- **A6 (Tree) — Choice of depth & root split:** I tested decision trees of increasing depth and chose a maximum depth of 5 to keep the rules compact and readable while avoiding the growing train–test overfitting gap of an unlimited tree; its first split on curing age makes physical sense because concrete needs hydration time to gain strength.
- **A7 — Dangerous error & chosen threshold:** On a construction site, a false positive (approving weak concrete as meeting the 40 MPa grade) is the dangerous error and is controlled by precision; I raised the decision tree's probability threshold to strongly cut false approvals, accepting the trade-off of rejecting more good mixes for extra testing.
- **A8 — Feature importance & causation:** I compared raw and standardised linear coefficients, tree importances, and permutation importances, showing that raw coefficients are misleading due to different units while all fair methods agree cement and age matter most—consistent with engineering knowledge, though predictive importance still reflects association rather than causation like in PW3.
- **Bonus A — Physics features:** Replacing raw age with the logarithm of age and water with the water-to-binder ratio dramatically boosted a simple linear model without adding extra features, showing that domain physics can beat blind polynomial complexity.
- **B1/B2 — Raw PCA:** I loaded the Italian wine chemistry dataset while keeping the cultivar labels hidden, noticed that proline has by far the widest numerical spread, and found that unscaled PCA lets proline completely dominate the first component—making raw PC1 a scale artefact rather than a real chemical summary.
- **B3 — Scaled PCA:** After standardising all measurements so every variable contributes equally, PCA spread variance across multiple components (needing eight for most of the variance), with the first two components separating polyphenol-rich wines from more acidic ones and darker, stronger wines from lighter ones, visually hinting at three groups.
- **B4 — K-Means init & elbow:** Running K-Means from single random starts produced slightly different local minima, which running multiple starts resolves by keeping the best partition; plotting inertia across cluster counts revealed a clear elbow at three clusters, since simply minimising inertia would trivially put every wine in its own cluster.
- **B5 — Cluster chemistry (k=3):** Converting the three cluster centres back into real chemical units revealed three distinct wine profiles: one light-bodied and pale with lower alcohol, one dark and more acidic with very low flavanoids, and one full-bodied with high alcohol, proline, and phenolic content.
- **B6 & Bonus B — Reveal & supervised comparison:** Comparing the unsupervised clusters against the hidden grape varieties showed very high agreement when using scaled features or just the first two principal components, but poor agreement on raw unscaled data because proline dominates distances—confirming the cultivars have distinct chemistry; comparing this directly with a supervised KNN test split is not completely fair because clustering was scored in-sample with post-hoc label matching on all wines rather than out-of-sample on unseen test wines.
- **B7 — Snakemake (`snakemake --cores 1`):** I built a four-rule Snakefile connecting data download, Session A, and Session B; running it from a clean folder executes every rule in order, re-running reports nothing to do because outputs are up to date, and changing a hyperparameter in `sessionA.py` reruns only Session A and the final rule without re-downloading data from the internet.

