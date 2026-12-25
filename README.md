# BWF Doubles Match Prediction with GraphSAGE

Predicting the winner of badminton doubles matches (2018 to 2025) on a temporal player graph.

## Approach
- Merge match data from several CSV files, normalize player names and check aliases and duplicates.
- Split chronologically, with 2025 as the test period.
- Build quarterly graph snapshots with three edge types: `BEAT`, `LOST_TO` and `PARTNER_WITH`.
- Run leakage tests before modelling.
- Compare Elo, logistic regression, relational GraphSAGE (with and without `PARTNER_WITH`) and a GraphSAGE + Elo stack.

## Results (2025 test set, 4,129 matches)
| Model | Log-loss | Brier | Accuracy | AUC | ECE |
|---|---|---|---|---|---|
| Elo | 0.524 | 0.176 | 0.732 | 0.815 | 0.025 |
| Logistic regression | 0.509 | 0.171 | 0.741 | 0.826 | 0.019 |
| GraphSAGE without partner edges | 0.520 | 0.174 | 0.738 | 0.823 | 0.044 |
| GraphSAGE | 0.515 | 0.172 | 0.746 | 0.830 | 0.054 |
| **GraphSAGE + Elo stack** | **0.494** | **0.165** | **0.754** | **0.837** | **0.019** |

GraphSAGE alone ranks matches better than logistic regression but is less calibrated. Stacking it with Elo gives the best result on all five metrics.

## Files
- `Badminton_Graf.ipynb`: full pipeline
- `badminton_project/`: data loading helpers
- `archive-3/`: BWF World Tour data (see its README and LICENSE)

## Run
```bash
pip install -r requirements-project.txt jupyter
jupyter notebook Badminton_Graf.ipynb
```
The notebook reads `matches.csv`; set `GSD_DATA_DIR` to the folder that holds it.

**Stack:** Python, PyTorch, scikit-learn, pandas, NetworkX
