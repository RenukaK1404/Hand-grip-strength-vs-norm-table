# Grip-strength-reference-model
# Hand-grip strength: machine learning vs a conventional norm table

Code for: "Predicting isometric hand-grip strength from age, sex, smoking and leisure
activity: machine learning compared with a conventional norm table"
Authors: Renuka K, S. A. Priyanka, Raphel Rose J (Chennai Institute of Technology).


## What this does
- Predicts dominant-hand grip strength (kg) from age, sex, pack-years and leisure activity.
- Compares random forest, linear regression, SVR, gradient boosting and a sex-specific
  age-band norm table with nested, repeated 5-fold cross-validation (seed 42).
- Permutation importance, group statistics, illustrative profiles.
- The exponential-decay part is analytic and illustrative only: k is NOT estimated from these data.
- Not for clinical use.

## Data
Eika & Blomkvist (2019), Mendeley Data, https://doi.org/10.17632/zptvcx6yrx.1
Save the Excel file as data/rawdata.xlsx. Check the dataset's own licence on that page.
Used: Age, Gender (1 = male, 2 = female), Packyears, Smokingstatus,
Activitylevel sparetime, SHD (dominant-hand grip, kg).
Not used as predictors: reaction-time columns (RHD, RHND, RFD, RFND) and work activity.

## Run
pip install -r requirements.txt
python revision_analysis.py data/rawdata.xlsx    (about 10-15 minutes)
python make_figures.py data/rawdata.xlsx
Quick test: set N_REPEATS=2 before the first command.

## Outputs
outputs_revision/results_log.txt and CSV tables; figures/ for the figures.
Fig. 1 and Fig. 2 in the paper are hand-drawn schematics.

## Expected key results (to check your run)
n = 354; random forest nested CV: MAE 3.97 kg, R2 0.64; norm table MAE 3.98 kg;
age + sex only R2 0.644.

## Environment
Python [version]; packages as in requirements.txt.

## License
Code: MIT. The dataset has its own licence (see its Mendeley page).
