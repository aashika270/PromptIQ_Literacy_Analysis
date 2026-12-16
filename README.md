# Predicting Prompt-Engineering Literacy – Data Science Mini Project

**Course:** Data Science (M23BCA503) | **Semester:** V – CSE (Artificial Intelligence) | **AY:** 2026–2027
**Institution:** Maharaja Institute of Technology Mysore
**Team:** Team XX – *[member names and USNs]* | **Faculty:** *[name]*

## Problem statement
Scoring a prompt written for a generative-AI tool on six literacy criteria needs a trained assessor.
This project investigates whether the **quality band (Low / Mid / High) of a prompt can be predicted automatically from its text**,
and which prompt characteristics drive that prediction.

## Dataset
* **Name:** PELS – Prompt Engineering Literacy Scale: Dataset for Prompt Quality Assessment (v1)
* **Original source link:** *[paste link here – also in `01_Dataset/dataset_source.txt`]*
* 1,674 prompts · 5 domains (CAREER, GEN, CREATE, CODE, EDU) · six criterion scores (C1–C6) · final score · justification text.
* 1,665 prompts remain after removing 9 repeated prompts.

> **Leakage note:** the Final Score is an exact weighted sum of C1–C6 (0.15, 0.20, 0.20, 0.20, 0.15, 0.10) and the justification is generated from them,
> so the model uses **only the prompt text and its domain**.

## Results (test set, 333 unseen prompts)
| Metric | Value |
|---|---|
| Accuracy | 88.9 % |
| Macro precision / recall / F1 | 0.882 / 0.900 / 0.889 |
| Macro ROC-AUC | 0.968 |
| 5-fold CV accuracy (train) | 91.6 % |
| Mean accuracy, 10 random splits | 92.2 % |
| Majority-class baseline | 56.5 % |

Model: tuned **Random Forest** on 20 text-derived features. All 37 errors are between neighbouring bands.
Exact numbers are always in `05_Model_Results/model_results.txt`.

## Project structure
```
Team_XX_Prompt_Literacy_Analysis/
├── 01_Dataset/            PELS_original.xlsx, raw_dataset.csv, cleaned_dataset.csv, features_dataset.csv,
│                          selected_features.json, dataset_source.txt
├── 02_Jupyter_Notebooks/  01_Problem_Definition_and_Data_Collection.ipynb
│                          02_Data_Preparation.ipynb
│                          03_Statistical_Analysis.ipynb
│                          04_Exploratory_Data_Analysis.ipynb
│                          05_Feature_Engineering_and_Selection.ipynb
│                          06_Machine_Learning.ipynb
│                          07_Model_Evaluation.ipynb
│                          08_Interpretation_and_Conclusion.ipynb
├── 03_Source_Code/        data_preprocessing.py, visualization.py, model_training.py
├── 04_Visualizations/     histograms.png, boxplots.png, scatterplots.png, correlation_heatmap.png (+ extra figures)
├── 05_Model_Results/      evaluation_metrics.csv, model_results.txt (+ saved model, CV and tuning tables, test predictions)
├── 06_Project_Report/     Mini_Project_Report.pdf, Mini_Project_Report.docx
├── 07_Presentation/       Mini_Project_Presentation.pptx
├── README.md
└── requirements.txt
```

## How to run
1. Install Python 3.9+ and the libraries: `pip install -r requirements.txt`
2. Open a terminal **inside the `02_Jupyter_Notebooks` folder** and start Jupyter: `jupyter notebook`
   (the notebooks use relative paths such as `../01_Dataset/`, so they must be started from this folder).
3. Run the notebooks **in order 01 → 08** (*Kernel → Restart & Run All* in each). Every notebook already contains saved outputs.
   Each notebook writes files that the next one reads (cleaned data → features → model → results).
4. Results are reproducible: random seed 42 is used everywhere.

## The eight Data Science tasks
| Task | Notebook |
|---|---|
| 1 Problem definition & data collection | 01 |
| 2 Data preparation | 02 |
| 3 Statistical analysis | 03 |
| 4 Exploratory data analysis | 04 |
| 5 Feature engineering & selection | 05 |
| 6 Machine learning | 06 |
| 7 Model evaluation | 07 |
| 8 Interpretation & conclusion | 08 |
