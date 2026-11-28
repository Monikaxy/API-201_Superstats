# API-201 Superstats — NAVCO 2.1 replication

[View the results report](https://monikaxy.github.io/API-201_Superstats/)

This repository reproduces the figures and tables for our API-201 final exercise on government concessions and extreme repression in violent and nonviolent resistance campaigns. The analysis includes 2,715 campaign-years from 384 campaigns between 1945 and 2013.

## Run the analysis

Install Python 3.13. Download and extract the repository using **Code → Download ZIP**, then open a terminal in the folder containing `navco_replication111.py` and the Excel workbook.

### macOS or Linux

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install pandas==2.3.3 numpy==2.3.4 matplotlib==3.10.7 xlrd==2.0.2
./.venv/bin/python navco_replication111.py "NAVCO2-1_ForPublication(1).xls" --ci clustered
```

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install pandas==2.3.3 numpy==2.3.4 matplotlib==3.10.7 xlrd==2.0.2
.\.venv\Scripts\python.exe navco_replication111.py "NAVCO2-1_ForPublication(1).xls" --ci clustered
```

The script writes the HTML report, three figures, and six CSV tables to `navco_results/`. It opens `navco_results/index.html` in the default browser. If the browser does not open automatically, double-click the HTML file. The `--ci clustered` flag uses campaign-clustered confidence intervals, as in the memo.

## Data source

Erica Chenoweth and Christopher Wiley Shay. 2019. *NAVCO 2.1 Dataset*. Harvard Dataverse. [doi:10.7910/DVN/MHOXDV](https://doi.org/10.7910/DVN/MHOXDV).
