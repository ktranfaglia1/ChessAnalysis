# Chess Openings and Elo: Patterns and Predictions of Game Outcomes

**A data science study of 6.25 million Lichess games: how player rating and opening choice relate to game outcomes, and how well they predict who wins.**

[Read the paper (PDF)](Tranfaglia_2024_ChessAnalysis.pdf) · [Analysis notebook](ChessAnalysis.ipynb)

Written for DSCI 470 (Research Methods in Data Science) at Salisbury University, December 2024.

## Research questions

1. How do opening choices and event types differ across Elo ratings? Are certain openings more likely in specific events or Elo ranges?
2. How do rating differences and player Elo groups affect game outcomes, and how predictable are results?
3. Which game features, alongside Elo difference, help predict the result, and what does that mean for matchmaking?

## Data

The [Lichess chess games dataset on Kaggle](https://www.kaggle.com/datasets/arevel/chess-games) has **6.25 million** online games played on Lichess.org in July 2016. Each game has 15 features, including:
- event type and result;
- both players' Elo and post-game rating change;
- ECO code and opening name;
- time control and termination;
- the full move text.

## Method

- **Preprocessing (pandas):**
  - Frequency analysis of openings, time controls, events, terminations and Elo groups.
  - Consistency checks, and a cap of the top 50 values for categorical features.
- **Feature engineering:**
  - Elo groups: Beginner ≤ 1200, Intermediate ≤ 1800, Advanced ≤ 2000, Expert ≤ 2200, Master > 2200.
  - The average Elo of each match.
  - The Elo difference.
  - A **generalized opening** that merges variations under one name (for example, every "Sicilian Defense: …" line).
  - A white-win probability for each Elo-difference bin.
- **Visualization (Matplotlib, Seaborn):** distributions, box plots, stacked bars, heatmaps, and a comparison of observed win rates with the Elo logistic formula.
- **Modeling (scikit-learn):** a train/test split, accuracy, cross-validation and confusion matrices for:
  - **logistic regression** on Elo features only (Elo difference, White Elo, Black Elo, average Elo);
  - a **random forest** that adds the event, time control, generalized opening and the engineered win probability.

## Key findings

- **Openings:**
  - The Sicilian, French, Queen's Pawn and Scandinavian are popular at every level.
  - Some openings belong to particular groups: the English and Caro-Kann among Experts and Masters, the Queen's Gambit for Advanced players, and the King's Pawn and Van't Kruijs for Beginners.
  - Some are tied to particular formats: the Italian Game in classical tournaments, the Modern Defense in bullet.
- **Events:** average Elo rises steadily from correspondence, through classical, blitz and bullet, to tournament formats. Bullet tournaments have the strongest players.
- **Outcomes:**
  - White's win rate rises from **50%** at even ratings to **93%** at a 500+ point advantage, while draws fall from about 5% to 1%.
  - Observed rates closely follow the Elo logistic formula. The data falls slightly below it, mostly because of draws.
- **Prediction:**
  - Logistic regression on Elo features alone reached **64.9%** accuracy, against a 50% baseline.
  - Adding openings, events and time controls in a random forest **did not help**: 60.2% cross-validated accuracy.
  - Feature importance confirmed **Elo difference** as by far the strongest predictor.
  - Conclusion: better prediction needs data beyond the game record, such as recent form, move quality and time pressure.

## Running the notebook

```bash
pip install pandas matplotlib seaborn scikit-learn jupyter
jupyter notebook ChessAnalysis.ipynb
```

The dataset isn't included because of its size. Download it from [Kaggle](https://www.kaggle.com/datasets/arevel/chess-games) and save it as `Data/Big_chess_data.csv` (the `Data/` folder is git-ignored).

## Repository contents

| File | Description |
|---|---|
| `ChessAnalysis.ipynb` | Full analysis: exploration, feature engineering, visualizations and models |
| `Tranfaglia_2024_ChessAnalysis.pdf` | The research paper (29 pages, with appendices of every figure) |

## Author

**[Kyle Tranfaglia](https://github.com/ktranfaglia1)**. Advised by Dr. Kyle Teller, Department of Mathematics, Salisbury University.

## License

[MIT](LICENSE)
