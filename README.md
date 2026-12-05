# Churn bancaire — Régression logistique vs Random Forest

Dataset : Bank Customer Churn (Churn_Modelling.csv, Kaggle) — 10 000 clients, 14 colonnes, 0 valeur manquante, 0 doublon.
Objectif : prédire `Exited` (le client quitte la banque). Taux de churn : 20,4 %.

## Lancer
    pip install -r requirements.txt
    python churn_bancaire.py

## Méthode
- Suppression de RowNumber, CustomerId, Surname ; one-hot sur Geography et Gender
- Split 80/20 stratifié, standardisation (régression logistique), class_weight="balanced"
- Évaluation : Accuracy, Precision, Recall, F1, AUC (+ AUC en validation croisée 5 plis)

## Résultats (jeu de test)
| Modèle | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Régression logistique | 0.714 | 0.387 | 0.700 | 0.499 | 0.777 |
| Random Forest | 0.816 | 0.535 | 0.742 | 0.621 | 0.865 |

Meilleur modèle : Random Forest (AUC 0.865, CV5 0.860).

## Facteurs clés du churn (Random Forest)
Âge (0.34), nombre de produits (0.23), solde (0.11). Churn plus élevé en Allemagne, chez les femmes, les clients inactifs et les 40–60 ans.

## Fichiers
- churn_bancaire.py : code complet
- Churn_Modelling.csv : données
- resultats_modeles.csv : métriques
- top100_clients_a_risque.csv : 100 clients du jeu de test avec la plus forte proba de départ
- figures/ : EDA, ROC, matrices de confusion, importances, coefficients
