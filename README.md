# AI-Pulse AutoResearch

An AI agent autonomously conducts applied ML research — cleaning, feature engineering, and model selection — to maximize R² on a regression task.

## Dataset

Insurance charges prediction (Kaggle). Features: age, sex, bmi, children, smoker, region. Target: `charges`.

## Results

| Experiment | R² | Description |
|---|---|---|
| Baseline | -0.0009 | Predict the mean |
| 1 | 0.7836 | Linear regression + one-hot encoding |
| 2 | 0.8795 | Switched to GradientBoostingRegressor |
| 7 | 0.8823 | Added interaction features (BMI×smoker, BMI×children, age×bmi) |
| 19 | 0.8845 | Tuned subsample=0.9, min_samples_split=5 |
| 21 | **0.8857** | Tuned learning_rate=0.08, n_estimators=150 |

**Best R²: 0.8857** (up from -0.0009 baseline)

### Key Finding

The single biggest improvement came from switching from linear regression to **GradientBoostingRegressor** (+0.096 R²), accounting for more than half the total gain.

## How to Run

```bash
python prepare.py   # One-time data split
python model.py     # Train and evaluate
```

## Project Structure

```
├── config.py          # Fixed settings (read-only)
├── prepare.py         # Data split & evaluation (read-only)
├── model.py           # Agent-modified: cleaning, features, model
├── data/
│   ├── train.csv
│   ├── test_features.csv
│   └── test_target_LOCKED.csv
├── results.tsv        # Experiment log
└── program.md         # Agent instructions
```
