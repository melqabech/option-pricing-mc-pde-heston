# Pricing d'options : Monte-Carlo vs différences finies, et calibration de Heston

Projet de finance quantitative. Il compare les deux grandes familles de méthodes numériques de pricing
sur des options dont le prix exact est connu (call européen et calls à barrière sous Black-Scholes),
puis il calibre le modèle de **Heston** sur des surfaces de volatilité de marché et mesure le **risque
de modèle** sur les options à barrière.

## Questions
1. Quelle méthode atteint une précision donnée au moindre coût : Monte-Carlo (avec ou sans réduction de
   variance, quasi-Monte-Carlo) ou différences finies ? Avec quelle qualité de Greeks ?
2. Comment traiter correctement une barrière : surveillance discrète ou continue, correction de
   Broadie-Glasserman-Kou, pont brownien, barrière sur la grille de l'EDP ?
3. Heston calibré sur une vraie surface : quelle qualité d'ajustement, quelles limites, et quel impact
   sur le prix des barrières par rapport à Black-Scholes ?

## Méthodologie
| Étape | Contenu | Code |
|---|---|---|
| 1. Formules fermées | Black-Scholes, Greeks, vol implicite (Newton protégé + Brent), barrières de Reiner-Rubinstein, correction BGK | `src/black_scholes.py` |
| 2. Monte-Carlo | simple, antithétique, variable de contrôle, combinaison, QMC Sobol brouillé ; Greeks trajectoriels, rapport de vraisemblance, mixte, différences finies à nombres communs ; barrières discrètes et pont brownien | `src/monte_carlo.py` |
| 3. Différences finies | θ-schéma en log-prix, Crank-Nicolson + démarrage de Rannacher, payoff lissé, barrière posée sur le bord de la grille | `src/finite_differences.py` |
| 4. Heston | fonction caractéristique « little trap », formule de Lewis (Gauss-Legendre vectorisé et quadrature adaptative), schéma QE d'Andersen | `src/heston.py`, `src/monte_carlo.py` |
| 5. Calibration | moindres carrés bornés sur les écarts de vol implicite, options hors de la monnaie, 6 départs, test de stabilité | `src/calibration.py` |
| 6. Expériences et rapport | figures, tables, `results.json`, rapport LaTeX généré | `src/experiments.py`, `src/report.py` |

## Résultats principaux
**Méthodes numériques** (call ATM, S = K = 100, T = 1, r = 3 %, σ = 20 %, prix exact 9,4134)

| Méthode | Temps pour une erreur de 10⁻³ |
|---|---|
| Monte-Carlo simple | ≈ 6 s |
| antithétique + variable de contrôle (variance ÷ 36) | ≈ 150 ms |
| quasi-Monte-Carlo Sobol (erreur en N⁻¹) | ≈ 6 ms (dont ≈ 5 ms de coût fixe de génération) |
| **Crank-Nicolson + Rannacher** (grille 100 × 50) | **≈ 2 ms** |

- L'EDP converge à l'ordre 2 pour le prix, le delta et le gamma (ordres observés 1,99 / 2,00 / 2,04).
  Sans démarrage de Rannacher, Crank-Nicolson oscille et l'erreur sur le gamma ATM est plus de 20 000 fois plus grande.
- **Barrières** : l'EDP retrouve les formules fermées à 10⁻⁵ près. Avec 12 dates de surveillance,
  l'up-and-out discret vaut 27 % de plus que le continu. Le pont brownien supprime ce biais dès 12 dates.

**Calibration de Heston** (données réelles publiées, voir `data/README.md`)

| Surface | Cotations | RMSE (points de vol) | Σ écarts² | Référence publiée |
|---|---|---|---|---|
| DAX (Sepp, 2003) | 104 | 1,31 | **177,23** | **177,2** (Sepp, QuantLib) |
| Indice actions 01/03/2010 (Andreasen-Huge) | 155 | 0,62 | 58,98 | – |

- La calibration du DAX **retrouve la valeur publiée** : c'est une validation externe de toute la chaîne.
- Limites visibles : erreur de 2,4 points à 2 semaines, paramètres extrêmes (κ = 15,7 ; σ = 3,36 ; Feller
  violée) et instables quand on retire l'échéance la plus courte (κ = 5,8 ; σ = 1,54). Une diffusion seule ne
  produit pas assez de skew à court terme.

**Risque de modèle** : calls à barrière 1 an sur le DAX, Heston calibré (MC QE, 200 000 trajectoires) contre
Black-Scholes à la vol ATM du même modèle

| Option | Heston | BS vol ATM | Écart |
|---|---|---|---|
| down-and-out, H = 85 % | 468,4 | 482,6 | +3 % |
| down-and-out, H = 95 % | 237,9 | 232,8 | −2 % |
| up-and-out, H = 115 % | 25,1 | 9,8 | **−61 %** |
| up-and-out, H = 130 % | 167,2 | 84,6 | **−49 %** |

Les deux modèles s'accordent sur le call vanille ATM, mais Black-Scholes sous-évalue fortement les
up-and-out. Prendre la vol implicite au niveau de la barrière ne corrige que partiellement l'écart (−52 % et −35 %) :
le prix d'une barrière dépend de la dynamique du smile.

Rapport complet : [`reports/rapport_pricing_options.pdf`](reports/rapport_pricing_options.pdf)

## Structure
```
option_pricing/
├── data/raw/                 # surfaces de vol implicite publiées (voir data/README.md)
├── notebooks/                # 01 Black-Scholes → 04 calibration Heston (exécutés)
├── src/
│   ├── config.py             # chemins, cas de référence, grilles, graines
│   ├── black_scholes.py      # prix, Greeks, vol implicite, barrières, BGK
│   ├── monte_carlo.py        # MC européen, réduction de variance, Greeks, barrières, Heston QE
│   ├── finite_differences.py # Crank-Nicolson + Rannacher en log-prix, barrières
│   ├── heston.py             # fonction caractéristique, formule de Lewis
│   ├── calibration.py        # calibration aux vols implicites
│   ├── data_loading.py       # surfaces DAX, Andreasen-Huge, fichier personnel
│   ├── experiments.py        # toutes les expériences du rapport
│   ├── plots.py              # style graphique
│   └── report.py             # génération et compilation du rapport LaTeX
├── reports/                  # rapport PDF + .tex, figures/, tables/, results.json
├── tests/                    # 29 tests unitaires (pytest)
└── run_pipeline.py           # exécute tout le projet
```

## Reproduire
```bash
pip install -r requirements.txt
python run_pipeline.py          # ≈ 1 min sur 4 cœurs
python -m src.report            # rapport PDF (nécessite pdflatex)
pytest -q                       # 29 tests, ≈ 5 s
```

## Tests
Chaque méthode doit retrouver une référence indépendante : formules fermées (prix, Greeks, barrières),
valeur de Hull (exemple 15.6), valeur publiée de Fang et Oosterlee (2008) pour Heston (5,785155450),
limite σ → 0 de Heston vers Black-Scholes, Monte-Carlo QE contre Fourier, ordre 2 de l'EDP, disparition
des oscillations de gamma avec Rannacher, calibration sur données synthétiques qui retrouve les vrais
paramètres, et SSE de 177,2 sur le DAX.

## Limites et extensions
- Surfaces publiées et anciennes : le module `data_loading.load_generic` accepte une chaîne d'options récente.
- Le pont brownien sous Heston utilise la variance moyenne du pas (approximation). Le résultat est stable entre 252 et 1 000 pas.
- Extensions naturelles : modèle de Bates (sauts) pour le skew court, volatilité locale de Dupire pour
  comparer des modèles qui reproduisent tous la même surface, schéma ADI pour l'EDP de Heston en 2D.
