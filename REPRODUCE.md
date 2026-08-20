# Reproduction guide

This guide covers the public Python tests and deterministic validation of frozen result tables. It also states the boundary for the released MATLAB scripts.

## 1. Obtain the code

```bash
git clone https://github.com/comgmail202606-spec/storage-backed-upqc-surrogates storage-backed-upqc-surrogates
cd storage-backed-upqc-surrogates
```

## 2. Create the verified Python environment

The supplied environment file records the dependency versions observed in the verified release environment without recording a user name, host name, hardware identifier, or installation path.

```bash
conda env create -f environment.yml
conda activate storage-backed-upqc-surrogates
python -m pip install -e ./python
```

The locked PyTorch package is the verified CUDA 12.8 build. The unit tests and frozen-table validation do not require a GPU.

## 3. Run the Python tests

```bash
python -m pytest -q python/tests
```

The tests exercise data loading, schema validation, model construction, physics terms, split handling, metrics, calibration, and evaluation utilities.

## 4. Validate and materialize the public tables

```bash
python analysis/public_analysis.py --results-root results --output-root reproduced-results
```

The command validates and materializes the frozen public table set. It verifies exact model coverage and file hashes while retaining B1, B2, B3, B4, and the nonselected M comparison. It does not retrain the models or recompute every statistic from raw trajectories.

## 5. Obtain and inspect the dataset

Download the dataset from https://doi.org/10.5281/zenodo.22025601 (DOI `10.5281/zenodo.22025601`). After extraction, compare the archive members with `checksums.csv` and `manifest.json` before analysis. The expected MAT-file total is 1,219: 245 engineering-reference files, 950 multicontext development files, and 24 multicontext pilot files.

## MATLAB boundary

The trajectory files were generated with MATLAB R2022b using Simulink and Simscape Electrical (Specialized Power Systems). The released MATLAB files document scenario construction, parameter mapping, generation, and validation logic. The reference simulation model is not distributed, so the simulation-data generation scripts cannot be run end to end from this release alone.

Python testing and frozen-table validation are independent of MATLAB. The dataset is simulation-only and contains no field measurements.

## Expected interpretation

Successful execution verifies the released software interfaces and materializes the frozen public tables. It does not repeat model training, independently regenerate every statistic, establish hardware behavior, certify a controller, or extend the findings beyond the released simulation design.
