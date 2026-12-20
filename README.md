# Injected sulfur is not a valid proxy for regional aerosol response

Li Jintao, Masoud Rostami, Li-Yun Fu

Code and model outputs for the study of the 536 and 540 CE volcanic eruptions.
The analysis links ice-core sulfate deposition to stratospheric aerosol optical
depth and shows that the ranking of the two eruptions reverses when the optical
response is averaged over the Northern Hemisphere instead of the globe.

- `analysis/` runs the sulfur-mass inference and the optical summaries.
- `scripts/` and `render/` generate the figures and check the reported values.
- `data/tables/` holds the model outputs reported in the paper.
- `data/plot/` holds the values behind each figure.
- `climate/` holds the longwave-absorption calculations and the reader for the
  archived model fields.

## Reproduce

Install the dependencies in `requirements.txt`, then run

```
python -I -B render/verify_values.py
python -I -B scripts/check_repository.py
python -I -B scripts/test_repository.py
```

The figures are redrawn with

```
python -I -B render/compose.py --out build/selected --svg
```

## Input data

Core deposition and chronology follow Toohey et al. 2016
(doi:10.1007/s10584-016-1648-7), Sigl et al. 2013 and 2015, and the
sulfur-isotope fractions follow Burke et al. 2023
(doi:10.1073/pnas.2221810120). The eVolv2k catalogue is on PANGAEA
(doi:10.1594/PANGAEA.971968), the MPI-ESM ensemble at
doi:10.11582/2022.00029, and the tree-ring reconstructions at
doi:10.25921/w7sr-x735. The EVA_H model fields and the raw ice-core archives
are obtained from those sources or from the authors on request.
