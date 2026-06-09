# SpectralOT

Companion code for reproducing the figures in *Fast Whole-Brain, Geometry-Aware Functional Alignment for Cross-Subject Decoding* (CCN 2026), [DOI: 10.32470/gn6tuko](https://doi.org/10.32470/gn6tuko).

## Installation

Clone the repository and install in a dedicated Python environment:

```bash
git clone https://github.com/pbarbarant/spectralot.git
cd spectralot
pip install -e .
```

## Datasets

Some experiments require two datasets. Follow the setup instructions for each before running them:

- **IBC** [individual-brain-charting/api](https://github.com/individual-brain-charting/api)
- **CNeuromod THINGS** [courtois-neuromod/things.glmsingle](https://github.com/courtois-neuromod/things.glmsingle)

Once downloaded, update the dataset paths in `scripts/conf.py`.

## Running the experiments

Each script in `scripts/` is self-contained and reproduces one figure from the paper. Run them individually, for example:

```bash
python scripts/figure03.py
```

> **Note:** The full suite of experiments is computationally intensive. Running on a Slurm cluster is strongly recommended.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{spectralot2026,
  title      = {Fast Whole-Brain, Geometry-Aware Functional Alignment for Cross-Subject Decoding},
  author     = {Barbarant,  Pierre-Louis and Meyniel,  Florent and Thirion, Bertrand},
  collection = {CCN 2026},
  booktitle  = {Proceedings of Cognitive Computational Neuroscience 2026},
  DOI        = {10.32470/gn6tuko}
  year       = {2026},
  publisher  = {Cognitive Computational Neuroscience},
}
```
