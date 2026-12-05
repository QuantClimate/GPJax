"""The Gaussian process baseline of ClimateBench, reproduced with GPJax.

ClimateBench is a benchmark for emulators of the Earth system model NorESM2
(Watson-Parris et al., 2022, Journal of Advances in Modeling Earth Systems,
https://doi.org/10.1029/2021MS002954). An emulator gets the emissions of a
scenario and predicts the annual climate fields of NorESM2 under that
scenario.

The reference model is in the notebook ``baseline_models/ClimateBenchGP_tas.ipynb``
of https://github.com/duncanwp/ClimateBench, with its helper module
``baseline_models/utils.py``. The benchmark's scores are computed in
``analysis_notebooks/paper_figures.ipynb``. The reference uses GPflow, eofs and
pandas. This reproduction uses GPJax, NumPy and xarray.

Modules:
    data: the inputs (emissions) and the outputs (climate fields) of the model.
    model: the kernel, the model, the fit and the prediction.
    metrics: the benchmark's normalised root mean square errors.
    run_tas: the script that reproduces the baseline for near-surface air
        temperature (``tas``).
"""
