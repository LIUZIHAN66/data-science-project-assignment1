# Predicting house sale prices in King County

**Completed coursework · CISC7204 Assignment 1, Module 6**

## Research question

How do sale prices vary with living area, and how much do additional home features and quadratic terms improve price predictions for held-out sales? The analysis covers 21,613 recorded home sales in King County, Washington, from May 2014 to May 2015.

## Data source and usage permissions

Harlfoxem published [House Sales in King County, USA](https://www.kaggle.com/harlfoxem/housesalesprediction/home) on Kaggle and lists its license as CC0 (public domain). This analysis uses the version distributed by IBM Skills Network for the course, which has missing values in some bedroom and bathroom entries. The reproduction script reads the [course CSV](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-DA0101EN-SkillsNetwork/labs/FinalModule_Coursera/data/kc_house_data_NaN.csv) directly. The repository includes aggregate results and charts. Property-level records, parcel identifiers, and exact coordinates stay out of the published files.

## Methods and tools

The script uses pandas to compute median sale prices by living-area group, Matplotlib to draw the charts, and scikit-learn to compare three regression models. It evaluates all three on the same random 85/15 train/test split (`random_state=1`). The models use either living area alone or 11 features including floor area, building grade, waterfront status, and latitude. The imputer learns means from the training data. The two ridge pipelines also standardize the features using the training data, and the quadratic pipeline adds squared terms and pairwise interactions. Both ridge models use `alpha=0.1`.

## Key findings

The median recorded price was **$285,000** for homes under 1,000 square feet and **$860,000** for homes of 3,000 square feet or more. These are descriptive group medians.

![Median sale prices rise across five living-area groups, from $285,000 to $860,000.](results/price-by-living-area.png)

The quadratic ridge model performed best of the three on the **3,242 held-out sales**. Its R² was **0.712**, compared with **0.648** for linear ridge. It reduced the mean absolute error by about **$17,400**.

| Model | Test R² | Test mean absolute error |
| --- | ---: | ---: |
| Living area only | 0.491 | $174,799 |
| Linear ridge | 0.648 | $135,857 |
| Quadratic ridge | 0.712 | $118,490 |

![Test R² was 0.491 for living area only, 0.648 for linear ridge, and 0.712 for quadratic ridge.](results/model-comparison.png)

**Limitation.** The test split contains sales from the same county and time period as the training data. The results describe performance on this historical sample. Performance on later sales or in other counties would require separate testing.

## Reproduce the analysis

Clone the repository and run these commands from its root with Python 3.14.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1` instead of the `source` command. The default run reads the course CSV from its public download URL. To use a local copy, run `python analysis.py --data /path/to/kc_house_data_NaN.csv`. The script regenerates the two PNG charts and [aggregate results](results/summary.json) in `results/`.
