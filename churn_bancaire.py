# Churn bancaire : Régression logistique vs Random Forest

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score

# 1. Charger les données
df = pd.read_csv("Churn_Modelling.csv")
print("Valeurs manquantes :", df.isna().sum().sum())
print("Taux de churn :", round(df["Exited"].mean() * 100, 1), "%")

# 2. Préparer les données
df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])
df = pd.get_dummies(df, columns=["Geography", "Gender"], drop_first=True)

X = df.drop(columns=["Exited"])
y = df["Exited"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# 3. Entraîner les modèles
logreg = LogisticRegression(class_weight="balanced", max_iter=1000)
logreg.fit(X_train_sc, y_train)

foret = RandomForestClassifier(n_estimators=300, max_depth=10,
                               class_weight="balanced", random_state=42)
foret.fit(X_train, y_train)

# 4. Résultats : Régression logistique
pred = logreg.predict(X_test_sc)
proba = logreg.predict_proba(X_test_sc)[:, 1]
print("\nRégression logistique")
print("Accuracy :", round(accuracy_score(y_test, pred), 3))
print("Recall   :", round(recall_score(y_test, pred), 3))
print("F1       :", round(f1_score(y_test, pred), 3))
print("AUC      :", round(roc_auc_score(y_test, proba), 3))

# 4. Résultats : Random Forest
pred = foret.predict(X_test)
proba = foret.predict_proba(X_test)[:, 1]
print("\nRandom Forest")
print("Accuracy :", round(accuracy_score(y_test, pred), 3))
print("Recall   :", round(recall_score(y_test, pred), 3))
print("F1       :", round(f1_score(y_test, pred), 3))
print("AUC      :", round(roc_auc_score(y_test, proba), 3))

# 5. Variables les plus importantes
importance = pd.Series(foret.feature_importances_, index=X.columns)
importance = importance.sort_values()
importance.plot.barh(title="Importance des variables")
plt.tight_layout()
plt.savefig("importance_variables.png")
print("\nGraphique enregistré : importance_variables.png")

