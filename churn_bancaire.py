"""Churn bancaire - Régression logistique vs Random Forest
Dataset : Churn_Modelling.csv (Kaggle - Bank Customer Churn)
Lancer : python churn_bancaire.py
"""
import pandas as pd, numpy as np, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay)

SEED = 42
df = pd.read_csv("Churn_Modelling.csv")

# 1. Contrôle qualité
print("Shape:", df.shape, "| NaN:", int(df.isna().sum().sum()), "| doublons:", int(df.duplicated().sum()))
print("Taux de churn: %.1f%%" % (df.Exited.mean() * 100))

# 2. EDA rapide
fig, ax = plt.subplots(2, 3, figsize=(15, 8))
df.Exited.value_counts().plot.bar(ax=ax[0, 0], color=["#4C78A8", "#E45756"], title="Répartition Exited"); ax[0, 0].set_xticklabels(["Reste", "Part"], rotation=0)
for a, col in zip([ax[0, 1], ax[0, 2], ax[1, 0]], ["Geography", "Gender", "NumOfProducts"]):
    df.groupby(col).Exited.mean().mul(100).plot.bar(ax=a, color="#E45756", title=f"Churn (%) par {col}"); a.tick_params(axis="x", rotation=0)
df.groupby(pd.cut(df.Age, [17, 30, 40, 50, 60, 100]), observed=True).Exited.mean().mul(100).plot.bar(ax=ax[1, 1], color="#E45756", title="Churn (%) par tranche d'âge"); ax[1, 1].tick_params(axis="x", rotation=0)
df.groupby("IsActiveMember").Exited.mean().mul(100).plot.bar(ax=ax[1, 2], color="#E45756", title="Churn (%) par membre actif"); ax[1, 2].tick_params(axis="x", rotation=0)
plt.tight_layout(); plt.savefig("figures/01_eda.png", dpi=120); plt.close()

# 3. Préparation
X = df.drop(columns=["RowNumber", "CustomerId", "Surname", "Exited"])
X = pd.get_dummies(X, columns=["Geography", "Gender"], drop_first=True)
y = df.Exited
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
sc = StandardScaler().fit(Xtr)
Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

# 4. Modèles (class_weight pour le déséquilibre ~20% de churn)
models = {
    "Régression logistique": (LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED), True),
    "Random Forest": (RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=5,
                                             class_weight="balanced", random_state=SEED, n_jobs=-1), False),
}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
res, probas, preds = {}, {}, {}
for name, (m, scaled) in models.items():
    A, B = (Xtr_s, Xte_s) if scaled else (Xtr, Xte)
    m.fit(A, ytr)
    p = m.predict_proba(B)[:, 1]; yp = m.predict(B)
    probas[name], preds[name] = p, yp
    res[name] = {"Accuracy": accuracy_score(yte, yp), "Precision": precision_score(yte, yp),
                 "Recall": recall_score(yte, yp), "F1": f1_score(yte, yp), "AUC": roc_auc_score(yte, p),
                 "AUC_CV5": cross_val_score(m, A, ytr, cv=cv, scoring="roc_auc").mean()}
resdf = pd.DataFrame(res).T.round(3)
print("\n", resdf)
resdf.to_csv("resultats_modeles.csv")

# 5. Courbes ROC + matrices de confusion
plt.figure(figsize=(6, 5))
for name in models:
    fpr, tpr, _ = roc_curve(yte, probas[name]); plt.plot(fpr, tpr, label=f"{name} (AUC={res[name]['AUC']:.3f})")
plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("Faux positifs"); plt.ylabel("Vrais positifs"); plt.title("Courbes ROC"); plt.legend(); plt.tight_layout()
plt.savefig("figures/02_roc.png", dpi=120); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, name in zip(ax, models):
    ConfusionMatrixDisplay(confusion_matrix(yte, preds[name]), display_labels=["Reste", "Part"]).plot(ax=a, colorbar=False, cmap="Blues"); a.set_title(name)
plt.tight_layout(); plt.savefig("figures/03_confusion.png", dpi=120); plt.close()

# 6. Importance des variables
rf = models["Random Forest"][0]
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
imp.plot.barh(figsize=(7, 5), color="#4C78A8", title="Random Forest - importance des variables"); plt.tight_layout()
plt.savefig("figures/04_importance_rf.png", dpi=120); plt.close()
coef = pd.Series(models["Régression logistique"][0].coef_[0], index=X.columns).sort_values()
coef.plot.barh(figsize=(7, 5), color=np.where(coef > 0, "#E45756", "#4C78A8"), title="Régression logistique - coefficients (standardisés)"); plt.tight_layout()
plt.savefig("figures/05_coef_logreg.png", dpi=120); plt.close()
print("\nTop variables RF:\n", imp.sort_values(ascending=False).head(5).round(3))

# 7. Liste des clients à risque (meilleur modèle selon AUC)
best = max(res, key=lambda k: res[k]["AUC"]); print("\nMeilleur modèle (AUC):", best)
out = df.loc[Xte.index, ["CustomerId", "Surname", "Geography", "Age", "Balance", "NumOfProducts", "IsActiveMember", "Exited"]].copy()
out["proba_churn"] = probas[best].round(3)
out.sort_values("proba_churn", ascending=False).head(100).to_csv("top100_clients_a_risque.csv", index=False)
