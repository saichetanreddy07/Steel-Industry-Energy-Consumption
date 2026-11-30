# Steel Industry Energy Consumption Prediction

A regression project that predicts steel industry electricity consumption (`Usage_kWh`) from operating conditions, electrical measurements, and time based features. The project includes three analysis and modeling notebooks and a Streamlit interface backed by saved preprocessing and model artifacts.

## Problem Statement

Estimate energy consumption for a steel manufacturing observation using its operational and electrical inputs.

## Objectives

- Explore and prepare the 2018 steel industry energy consumption dataset.
- Compare regression models and tune selected candidates.
- Serialize the selected model and preprocessing transformer.
- Provide an interactive prediction interface.

## Dataset

- **Source:** The raw CSV is included at `dataset/raw/Steel_industry_data.csv`. Its external source or license is not documented in this repository.
- **Coverage:** 35,040 measurements at 15 minute intervals during 2018.
- **Target:** `Usage_kWh` (energy consumption in kWh).
- **Inputs used:** `weekstatus`, `day_of_week`, `nsm`, `load_type`, lagging and leading reactive power, lagging and leading power factor, `co2_emissions`, `hour`, `month`, `quarter`, and `season`.

## Project Workflow

### Sprint 1: Data Understanding and Preprocessing

- Inspect and clean the data, perform EDA, and engineer time features.
- Split the data and fit a reusable scaler and one hot encoder pipeline.

### Sprint 2: Baseline Modeling and Comparison

- Train and compare regression models using MAE, RMSE, and R².
- Rank candidates for tuning.

### Sprint 3: Tuning and Final Model

- Tune Decision Tree, Random Forest, and Gradient Boosting models with `GridSearchCV`.
- Select the best test set R² model and save the model and preprocessor.

### Sprint 4: Streamlit Application

- Collect prediction inputs in a Streamlit app.
- Deployment is not configured in this repository.

## Model Performance

The selected model is a tuned **Gradient Boosting Regressor**. The Sprint 3 notebook reports the following held out test metrics:

| Metric | Test result |
| --- | ---: |
| MAE | 0.3464 kWh |
| RMSE | 0.8613 kWh |
| R² | 0.9993 |

`co2_emissions` is closely correlated with energy consumption and accounts for about 97% of the model's feature importance in the notebook output. Interpret the reported scores with this relationship in mind; validate that this input is available and appropriate for the intended prediction setting.

## Streamlit Application

Users provide a date, time, load type, lagging and leading reactive power, lagging and leading power factor, and CO₂ emissions. The app applies the saved preprocessor and model, then displays predicted energy consumption in kWh.

## Project Structure

```text
.
??? app.py
??? artifacts/
?   ??? final_model.joblib
?   ??? preprocessor.joblib
??? dataset/
?   ??? processed/
?   ?   ??? X_test_processed.csv
?   ?   ??? X_train_processed.csv
?   ?   ??? y_test.csv
?   ?   ??? y_train.csv
?   ??? raw/
?       ??? Steel_industry_data.csv
??? notebooks/
?   ??? Sprint_1.ipynb
?   ??? Sprint_2.ipynb
?   ??? Sprint_3.ipynb
??? results/
?   ??? model_comparison.csv
?   ??? model_ranking.csv
?   ??? selected_models.csv
??? requirements.txt
??? README.md
```

## Installation

Use Python 3.10 or newer. From the repository root, create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Usage

Run the app from the repository root:

```bash
streamlit run app.py
```

The committed `artifacts/` files are loaded for predictions; model training is not required to run the app.

## Technologies Used

Python, pandas, NumPy, scikit-learn, SciPy, Matplotlib, Seaborn, Joblib, Jupyter Notebook, and Streamlit.

## Future Improvements

- Document the dataset provenance and license.
- Review the availability and timing of CO₂ emissions as a prediction input.
- Add input range validation based on observed training data.
- Deploy the Streamlit application.

## Author

Not specified in the repository.
