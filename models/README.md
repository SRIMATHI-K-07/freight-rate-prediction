# Freight Rate Prediction – Machine Learning Assessment

## Project Overview

This project uses machine learning to predict freight rates based on shipment details such as pickup location, delivery location, distance, equipment type, weight, and shipment date.

## Machine Learning Model

- Algorithm: CatBoost Regressor
- Task: Regression
- Evaluation metrics: MAE, RMSE, R² Score

## Project Structure

- `data/` – Input datasets
- `train_model.py` – Model training and prediction
- `score.py` – Prediction validation and December chart generation
- `requirements.txt` – Required Python libraries
- `validation_predictions.csv` – Final validation predictions
- `december_predictions.csv` – December predictions
- `scorer_results/` – Generated December chart
- `report.docx` – Assessment report

## Installation

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

## Run the Project

Train the model and generate predictions:

```bash
python train_model.py
```

Validate the generated prediction files:

```bash
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

## Model Evaluation

| Metric | Result |
|---|---:|
| MAE | 112.64 |
| RMSE | 527.94 |
| R² Score | 0.8697 |

## Outputs

The project generates validation predictions for 12,000 records and daily freight rate predictions for December 2025.

The December predictions are visualized in `scorer_results/candidate_december.png`.