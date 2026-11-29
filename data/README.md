# Dataset

**Diabetes 130-US Hospitals for Years 1999-2008**, from the UCI Machine Learning Repository.

| File | What it is |
| --- | --- |
| `diabetic_data.csv` | Raw UCI table: 101,766 hospital encounters, 50 columns |
| `IDS_mapping.csv` | Meanings of the admission type, admission source and discharge codes |
| `processed_37cols.csv` | Our processed table: 9 numeric features, 27 categorical features and the target `readmitted`, produced by `tabdiff.py` |

Changes in the processed table: identifier and mostly-missing columns are dropped, `?` becomes the category `empty`, age bands become an ordinal 0-9 number, and `readmitted` is 1 for any readmission and 0 otherwise.

The original UCI download, `diabetes+130-us+hospitals+for+years+1999-2008.zip`, is also in the repository's top folder.

## Licence and citation

The dataset is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/legalcode).

> Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J

Source: https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008
