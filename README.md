# Soft integral energy closure in trajectory surrogates for a 10-kV storage-backed UPQC: Backbone-dependent error patterns under context shifts

This repository contains the source code, configurations, validation utilities, and frozen result tables supporting the study. The work evaluates conditional-field and DeepONet trajectory surrogates, with and without a soft integral energy-closure term, for a storage-backed unified power quality conditioner (UPQC).

The evidence is simulation-only. It comes from a finite reference-simulator design and does not contain field measurements, hardware-in-the-loop measurements, or experimental measurements. The reported comparisons concern the released design support and should not be read as universal performance claims.

## Contents

- `python/`: Python package, configurations, command-line scripts, and tests.
- `matlab/`: scenario-design, parameter-mapping, generation, and validation scripts.
- `analysis/`: deterministic validation and materialization of the frozen public tables.
- `results/`: frozen engineering results, model-comparison tables, and figure data.
- `DATA.md`: dataset composition, variables, units, and evidence boundaries.
- `REPRODUCE.md`: environment setup and reproduction commands.

The public evidence preserves all evaluated model labels B1, B2, B3, B4, and M. M is retained as a nonselected comparison rather than omitted.

## Quick start

```bash
conda env create -f environment.yml
conda activate storage-backed-upqc-surrogates
python -m pip install -e ./python
python -m pytest -q python/tests
python analysis/public_analysis.py --results-root results --output-root reproduced-results
```

See `REPRODUCE.md` before attempting simulation-data regeneration. The reference simulation model and model checkpoints are not distributed in this release.

## Data

The simulation dataset is archived separately:

- DOI: `10.5281/zenodo.22025601`
- Record: https://doi.org/10.5281/zenodo.22025601

The archive contains 1,219 MAT files with accompanying design, index, and checksum records. See `DATA.md` and the dataset record for the exact partition structure.

## Citation

Use `CITATION.cff` for the code citation and cite the dataset record separately. Repository: https://github.com/comgmail202606-spec/storage-backed-upqc-surrogates

## Authors and contact

- Dongyang Li
- Taiyuan Yin
- Correspondence: netyeahh@yeah.net

## License

The code is released under the MIT License. The separately archived dataset is released under the Creative Commons Attribution 4.0 International License.
