# Notes d’implémentation

## Pourquoi une structure `src/` ?
On sépare :
- **métier (finance)** : `src/portefeuille.py`
- **optimisation** : `src/optimisation.py`
- **backtest** : `src/backtest.py`
- **visualisation** : `src/visualisation.py`
- **interface** : `app.py`

Cette organisation évite un `app.py` trop long, rend le code plus lisible et facilite les évolutions.

## Choix d’optimisation
Pour rester léger en dépendances, je n’utilise pas de solveur QP externe.
- **Risk Parity** : itération multiplicative, intuitive et robuste.
- **Max Sharpe** : recherche Monte Carlo sur le simplexe des poids (Dirichlet).
- **Min variance** : solution analytique non contrainte puis projection long‑only.

L’idée est de rester simple à comprendre, tout en gardant des résultats cohérents.
