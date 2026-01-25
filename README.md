# Tableau de bord de portefeuille & optimisation 

Cette application permet d’analyser un ensemble d’actifs à partir d’un historique de prix (CSV) :
- rendements, volatilité, Sharpe, drawdown,
- corrélations et contribution au risque,
- construction d’un portefeuille (poids manuels) ou optimisation simple,
- backtest avec rebalancement.

L’objectif est d’avoir un outil rapide à explorer via une interface, tout en gardant un code propre et structuré.

---

## Lancer l’application

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Données

Par défaut, l’application charge `data/prix_synthetiques.csv` (fourni).

Vous pouvez aussi utiliser vos propres données (CSV) tant que :
- la 1ʳᵉ colonne est une date,
- les autres colonnes sont des prix (un actif par colonne),
- pas de valeurs manquantes (ou alors elles seront gérées via un nettoyage simple).

---

## Optimisations disponibles

- Poids manuels : sliders, normalisation automatique (somme = 100%).
- Risk Parity : cherche des poids qui équilibrent les contributions au risque.
- Min Variance (pratique) : solution de base puis projection long‑only.
- Max Sharpe (Monte Carlo) : recherche aléatoire de portefeuilles long‑only (Dirichlet), puis sélection du meilleur Sharpe.

---

## Structure

- `src/portefeuille.py` : chargement CSV, rendements, métriques (Sharpe, drawdown, etc.)
- `src/optimisation.py` : allocations (Risk Parity, Min Var, Max Sharpe)
- `src/backtest.py` : backtest walk‑forward + rebalancement
- `src/visualisation.py` : graphiques Matplotlib
- `app.py` : interface Streamlit



