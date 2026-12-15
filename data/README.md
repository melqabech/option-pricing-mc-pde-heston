# Données

## Pourquoi des surfaces publiées
Les sites de cotations d'options (Yahoo Finance, CBOE, Deribit, Nasdaq) sont inaccessibles depuis
l'environnement de calcul du projet. On utilise donc deux surfaces de volatilité implicite **réelles et
publiées**, que la suite de tests de la bibliothèque QuantLib reprend comme données de référence. Elles
ont été extraites telles quelles des fichiers sources de QuantLib (dépôt `lballabio/QuantLib`,
`test-suite/hestonmodel.cpp` et `test-suite/andreasenhugevolatilityinterpl.cpp`).

| Fichier | Contenu | Source |
|---|---|---|
| `raw/dax_vol_surface.csv` | 104 volatilités implicites du DAX : 13 strikes (3 400 à 5 600) × 8 maturités (13 à 703 jours), spot 4 468,17 | Sepp (2003), *Pricing European-style options under jump diffusion processes with stochastic volatility: applications of Fourier transform* |
| `raw/dax_zero_curve.csv` | courbe zéro-coupon associée (3,41 % à 4,01 %, Actual/365, composition continue) | idem |
| `raw/ah2010_vol_surface.csv` | 155 volatilités implicites d'un indice actions au 1er mars 2010 : 12 maturités (0,025 à 5,77 ans), moneyness 0,51 à 1,47, spot 2 772,7, taux et dividendes nuls | Andreasen et Huge (2010), *Volatility Interpolation*, SSRN 1694972 |

Le DAX est un indice de performance (dividendes réinvestis) : `q = 0`. Comme dans le test QuantLib, les
maturités du DAX sont arrondies à la semaine (`(jours + 3) // 7` semaines).

**Validation externe** : Sepp (2003) et QuantLib publient la somme des carrés des écarts de volatilité
(en points) de la calibration Heston du DAX, 177,2. Le projet obtient 177,23.

## Utiliser vos propres cotations
Préparez un CSV avec les colonnes `maturity_years,strike,implied_vol` (une ligne par option, vol en
décimal), puis :

```python
from src import data_loading as dl, calibration as cal
s = dl.load_generic("data/raw/ma_chaine.csv", spot=5000.0, r=0.04, q=0.01)
res = cal.calibrate(s, cal.default_starts())
```
