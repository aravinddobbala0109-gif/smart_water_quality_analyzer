# Smart Water Quality Analyzer

A machine-learning classification project that predicts a water-quality category from measured water parameters. The workflow covers data auditing, exploratory data analysis (EDA), preprocessing, baseline model comparison, hyperparameter tuning, final evaluation, and model interpretability.

The target classes are **Good**, **Moderate**, and **Poor**.

> **Dataset note:** The notebooks use `smart_water_quality_prototype_samples_1_1000.csv`, a 1,000-row prototype dataset. Results reported here describe performance on this dataset and should not be interpreted as validation for real-world water safety decisions.

## Project Workflow

The project is organized into seven notebook stages:

1. **Data audit** (`01_data_audit.ipynb`)
   - Loads and inspects the dataset.
   - Checks dimensions, data types, missing values, duplicate rows, duplicate sample IDs, and ID continuity.
   - Reviews class distribution and numerical feature summaries.
   - Defines the development/test split using sample IDs.

2. **Exploratory data analysis** (`02_eda.ipynb`)
   - Examines class balance and individual feature distributions.
   - Uses histograms, box plots, violin plots, class-wise means, correlation analysis, and pair plots.
   - Checks potential outliers using the IQR rule.
   - Compares feature distributions between the development and test partitions.

3. **Preprocessing** (`03_preprocessing.ipynb`)
   - Selects eight numerical input features and the classification target.
   - Creates development and test datasets.
   - Saves the processed partitions as CSV files.
   - Keeps scaling inside model pipelines to avoid fitting the scaler on validation folds.
   - Uses `StandardScaler` for scale-sensitive models; tree-based models are trained without scaling.

4. **Baseline model training** (`04_model_training.ipynb`)
   - Compares Logistic Regression, K-Nearest Neighbors (KNN), Support Vector Machine (SVM), Decision Tree, and Random Forest.
   - Uses stratified 5-fold cross-validation.
   - Reports accuracy, macro precision, macro recall, and macro F1-score.
   - Selects models for further tuning based on cross-validation performance.

5. **Hyperparameter tuning** (`05_model_tuning.ipynb`)
   - Uses `GridSearchCV` with stratified 5-fold cross-validation and macro F1 as the selection metric.
   - Tunes Random Forest, SVM, and Logistic Regression.
   - Compares tuned results with baseline macro F1-scores.

6. **Final model evaluation** (`06_model_evaluation.ipynb`)
   - Trains the selected linear-kernel SVM pipeline on the complete development partition.
   - Evaluates predictions on the held-out test partition.
   - Produces a classification report, confusion matrix, and aggregate metrics.
   - Saves the trained pipeline as `water_quality_svm.pkl` and checks that the reloaded model reproduces predictions.

7. **Model interpretability and error analysis** (`07_model_interpretability.ipynb`)
   - Loads the saved model and evaluates it on the test set.
   - Inspects misclassified samples and class-wise error rates.
   - Examines feature distributions and class-wise feature means.
   - Calculates feature correlations with a numeric encoding of the target.
   - Exports evaluation and error-analysis tables to the results directory.

## Dataset

The raw input file is expected at:

```text
data/raw/smart_water_quality_prototype_samples_1_1000.csv
```

The dataset contains **1,000 samples** and **11 columns**:

- `Sample_ID`
- `pH`
- `Dissolved_Oxygen_mg_L`
- `BOD5_mg_L`
- `COD_mg_L`
- `Turbidity_NTU`
- `TDS_mg_L`
- `Nitrate_mg_L`
- `Temperature_C`
- `Water_Quality_Category` — prediction target
- `Reference_Assessment`

The eight numerical predictor features are:

| Feature | Description |
|---|---|
| `pH` | pH measurement |
| `Dissolved_Oxygen_mg_L` | Dissolved oxygen |
| `BOD5_mg_L` | Five-day biochemical oxygen demand |
| `COD_mg_L` | Chemical oxygen demand |
| `Turbidity_NTU` | Turbidity |
| `TDS_mg_L` | Total dissolved solids |
| `Nitrate_mg_L` | Nitrate concentration |
| `Temperature_C` | Temperature |

### Data audit findings

The audit notebook reports:

- 1,000 rows and 11 columns.
- No missing values.
- No duplicate rows or duplicate `Sample_ID` values.
- Continuous sample IDs from 1 through 1,000.
- Target distribution: 333 `Good`, 341 `Moderate`, and 326 `Poor` samples.

### Development and test split

The notebooks use a fixed ID-based partition:

| Partition | Sample IDs | Samples |
|---|---:|---:|
| Development | 1–800 | 800 |
| Test | 801–1,000 | 200 |

The test partition is kept separate from cross-validation and is used for the final evaluation.

## Models and Methodology

### Baseline models

The five baseline classifiers are:

- Logistic Regression
- K-Nearest Neighbors
- Support Vector Machine
- Decision Tree
- Random Forest

Baseline comparison uses stratified 5-fold cross-validation with `random_state=42`. Macro-averaged precision, recall, and F1 are used so each target class contributes equally to those metrics.

### Hyperparameter tuning

Grid search is performed for:

- **Random Forest:** number of trees, maximum depth, minimum samples split, and minimum samples per leaf.
- **SVM:** regularization parameter `C`, `gamma`, and kernel.
- **Logistic Regression:** regularization parameter `C`, solver, and class-weight setting.

The best tuned cross-validation macro F1-scores recorded in the notebook are:

| Model | Best CV Macro F1 |
|---|---:|
| SVM | 0.9600 |
| Random Forest | 0.9578 |
| Logistic Regression | 0.9551 |

The selected final estimator is an SVM with a linear kernel, `C=1`, and a `StandardScaler` preprocessing step.

## Results

### Baseline cross-validation

| Model | Mean Accuracy | Mean Macro F1 |
|---|---:|---:|
| Random Forest | 0.9562 | 0.9564 |
| Logistic Regression | 0.9500 | 0.9501 |
| SVM | 0.9488 | 0.9491 |
| KNN | 0.9400 | 0.9404 |
| Decision Tree | 0.9000 | 0.9008 |

### Final held-out test evaluation

The final linear SVM pipeline achieved the following results on the 200-sample test partition:

| Metric | Score |
|---|---:|
| Accuracy | **98.00%** |
| Macro Precision | 0.9804 |
| Macro Recall | 0.9799 |
| Macro F1-score | **0.9800** |

Per-class test performance:

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Good | 0.9710 | 1.0000 | 0.9853 | 67 |
| Moderate | 0.9701 | 0.9701 | 0.9701 | 67 |
| Poor | 1.0000 | 0.9697 | 0.9846 | 66 |

The confusion matrix, with rows as actual classes and columns as predicted classes in the order `Good`, `Moderate`, `Poor`, is:

```text
[[67,  0,  0],
 [ 2, 65,  0],
 [ 0,  2, 64]]
```

These are the results recorded in the supplied notebook outputs.

## Model Interpretability and Error Analysis

The interpretability notebook performs post-evaluation analysis, including:

- Listing misclassified test samples with their actual and predicted categories.
- Measuring error counts and error rates for each actual class.
- Comparing feature distributions across `Good`, `Moderate`, and `Poor` categories.
- Computing class-wise feature means.
- Calculating correlations between the numerical feature columns and an ordinal target encoding (`Good=0`, `Moderate=1`, `Poor=2`).
- Saving misclassified samples, final metrics, confusion matrix, and classification report.

The correlation analysis is exploratory; it does not by itself establish causation or feature importance for the SVM.

## Repository Structure

The notebooks expect a project layout similar to:

```text
smart-water-quality-analyzer/
├── data/
│   ├── raw/
│   │   └── smart_water_quality_prototype_samples_1_1000.csv
│   └── processed/
│       ├── development.csv
│       └── test.csv
├── model/
│   └── water_quality_svm.pkl
├── reports/
│   └── figures/
├── results/
│   ├── misclassified_samples.csv
│   ├── final_model_metrics.csv
│   ├── confusion_matrix.csv
│   └── classification_report.csv
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_model_tuning.ipynb
│   ├── 06_model_evaluation.ipynb
│   └── 07_model_interpretability.ipynb
└── README.md
```

Adjust the notebook locations or relative paths if your actual repository structure differs. In the supplied notebooks, paths such as `../data/raw` and `../data/processed` are relative to the notebook working directory.

## Installation

Create and activate a Python environment, then install the main dependencies:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install pandas numpy matplotlib seaborn scikit-learn jupyter joblib
```

## Running the Project

1. Place the raw CSV at `data/raw/smart_water_quality_prototype_samples_1_1000.csv`.
2. Open Jupyter Notebook or JupyterLab from the project directory.
3. Run the notebooks in numerical order, from `01_data_audit.ipynb` through `07_model_interpretability.ipynb`.
4. Ensure the processed data, model, reports, and results directories are available; the notebooks create some of these directories when saving outputs.
5. The evaluation notebook saves the trained model to `model/water_quality_svm.pkl`.

Run Jupyter with:

```bash
jupyter notebook
```

## Saved Artifacts

Depending on which notebooks have been run, the workflow creates:

- `data/processed/development.csv`
- `data/processed/test.csv`
- `model/water_quality_svm.pkl`
- `reports/figures/water_quality_distribution.png`
- `results/misclassified_samples.csv`
- `results/final_model_metrics.csv`
- `results/confusion_matrix.csv`
- `results/classification_report.csv`

## Limitations

- The supplied dataset is identified as a prototype dataset; its results may not generalize to measurements collected from real water sources.
- The model predicts the dataset's existing category labels. It is not a certified water-testing system and should not be used alone to determine whether water is safe to drink.
- The fixed sample-ID split is the split implemented in the notebooks. If IDs encode collection order, location, or another systematic factor, evaluate whether a random, stratified, grouped, or time-based split is more appropriate for the intended deployment.
- The reported test score is based on one held-out partition of 200 samples. Additional external validation is needed before real-world use.

## Future Improvements

- Validate the model on independently collected and laboratory-verified water-quality measurements.
- Add a documented prediction interface and input validation.
- Evaluate calibration and confidence estimates if predictions will support decisions.
- Monitor performance across locations, seasons, and measurement devices.
- Review regulatory standards and domain expertise before mapping sensor measurements to drinking-water safety decisions.

## License

Add the license and dataset attribution applicable to your project before public distribution.
