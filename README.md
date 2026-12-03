# Spacings of Discrete Order Statistics: Reproduction Code

This repository contains the code that reproduces every number, table and figure reported in Chapters 4 and 5 of the PhD thesis

> Dzidzornu, S. K.-B. (2026). *Generalised Distribution of Spacings of Discrete Order Statistics*. PhD thesis, Department of Statistics and Actuarial Science, University of Ghana.

Chapter 4 is a Monte Carlo simulation study that verifies the exact distribution of the spacings of discrete order statistics (Theorem 3.1 of the thesis) and the spacing-based maximum likelihood estimator built on the joint distribution of the spacing vector (Theorem 3.4). Chapter 5 applies the distribution to thirty years of Dutch ages at death, recorded in days, with a discrete generalised Pareto distribution (DGPD) as the parent.

## Contents

```
chapter4/
    run_all.py           Complete reproduction pipeline for the simulation study
chapter5/
    run_all.py           Complete reproduction pipeline for the data application
    spacing.py           Marginal DGPD fitting and the spacing mass function
    sppoint.py           Spacing mass function at individual rank-gap pairs, including ties
    tail_sample.py       Threshold, record and top-q excesses of each year
    exact_spacing.py     Exact spacing likelihood, estimates and profile-likelihood intervals
    forward_endpoint.py  Conditional leadership-gap survival function and the search for k*
    verify_theorem.py    Literal term-by-term transcription of the theorem, used to check spacing.py
```

## Requirements

Python 3 with `numpy`, `scipy`, `pandas`, `matplotlib` and `openpyxl`. Install them with

```
pip install -r requirements.txt
```

## Reproducing Chapter 4

Chapter 4 needs no external data. From the `chapter4` folder, run

```
python run_all.py
```

The script checks that truncating the infinite-support parents is negligible, verifies the implementation of Theorem 3.1 against a direct transcription of the theorem, verifies the exact spacing likelihood against Theorem 3.4, and then prints every table of the chapter and writes every figure to `./figs`. The noise-floor percentiles take about an hour and are switched off by default. Set `RUN_NOISE_FLOOR = True` in `run_all.py` to include them.

## Reproducing Chapter 5

The longevity data are the ages at death, in whole days, of Dutch residents born in the Netherlands who died in 1986 to 2015 at age 92 years or above, held in one spreadsheet per sex. The records originate from Statistics Netherlands (CBS) and were published by Einmahl, Einmahl and de Haan as supplementary material to their article. They are not redistributed here. Download them from

> Einmahl, J. J., Einmahl, J. H. J. and de Haan, L. (2019). *Limits to Human Life Span Through Extreme Value Theory* [Data set]. Taylor & Francis. https://doi.org/10.6084/m9.figshare.7578017

Place the two files, `ages_19862015__men.xlsx` and `ages_19862015__women.xlsx`, in the `chapter5` folder, or set `DATA_DIR` at the head of `run_all.py` to the folder holding them. Then, from the `chapter5` folder, run

```
python run_all.py
```

The script writes all figures and the results files to `./output` and prints every reported value. It takes about 60 minutes on two cores, of which about 30 minutes is the parametric-bootstrap Kolmogorov-Smirnov test. Set `RUN_KS = False` to skip that test.

To check the vectorised spacing mass function against the theorem as stated in the thesis, run

```
python verify_theorem.py
```

which reports the largest discrepancy across all ranks, at the level of floating-point rounding.

## Citation

If you use this code, please cite the thesis. Citation details are also given in `CITATION.cff`.

## Licence

The code is released under the MIT Licence. See `LICENSE`.
