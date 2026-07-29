# Hope Project 2026

This repository contains the code and educational materials for **Hope Project 2026**, a biosignal-based AI project focused on stress detection and panic-related risk analysis.

The project is organized into two subprojects:

```text
Hope_Project_2026/
├─ ppg_stress/   # Wrist PPG/BVP-based stress vs non-stress classification
├─ ppg_panic/    # Panic-related prediction experiments using physiological and survey features
└─ 교육자료_실습자료.ipynb  # Colab-based educational notebook
```

## 1. ppg_stress

`ppg_stress` contains the stress/non-stress binary classification pipeline built from wrist BVP signals.

Main workflow:

1. Label simplification for binary stress classification
2. BVP preprocessing
   - bandpass filtering
   - Kalman filtering
   - moving average smoothing
3. Windowing with Hanning window
4. Peak detection and NN interval calculation
5. Feature extraction
   - time-domain features
   - frequency-domain features
   - non-linear features
6. SVM-based classification and LOSO evaluation
7. BVP dashboard visualization

Final candidate experiment:

| Metric | Baseline | Final model |
|---|---:|---:|
| Accuracy | 92.83% | 94.08% |
| F1-score | 87.71% | 88.96% |
| AUC | 98.04% | 99.91% |

## 2. ppg_panic

`ppg_panic` contains panic-related prediction experiments using physiological, lifestyle, and survey-based features.

Main workflow:

1. Raw questionnaire and lifestyle data preprocessing
2. Feature construction
   - heart rate features
   - sleep features
   - step count features
   - survey-based features
3. XGBoost-based model training
4. Performance evaluation and SHAP-based interpretation

Experiment direction:

- Compare baseline physiological features with additional stress-related and survey-based features
- Analyze how feature groups affect prediction performance
- Use explainability results to support model interpretation

## 3. Educational Content

`교육자료_실습자료.ipynb` is a Colab-based educational notebook designed for high school students interested in biosignals, signal processing, and machine learning.

The notebook introduces the full analysis flow:

1. Understanding BVP signals and labels
2. Signal preprocessing
3. Peak detection and NN interval calculation
4. Windowing and feature extraction
5. SVM model training
6. Model evaluation
7. Baseline vs improved model comparison

## Repository Policy

Raw data, processed data, trained models, and experiment outputs are intentionally excluded from this repository.

Excluded examples:

- `data/`
- `outputs/`
- `.pkl`, `.npz`, `.joblib`, `.csv`, `.xlsx`
- generated figures and presentation files

This repository is intended to share the project code structure, analysis pipeline, and educational materials without redistributing private or large data files.

## Requirements

Each subproject may require common scientific Python packages such as:

- numpy
- pandas
- scipy
- scikit-learn
- matplotlib
- seaborn
- xgboost
- shap

Install dependencies according to the scripts you intend to run.

## License / Notice

This repository is released for educational and research purposes. Dataset access and use must follow the license and terms of the original data providers.
