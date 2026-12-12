# Geometry imprinting

Code and data for the paper
**"Training-free addition of unseen classes from rendered geometry"**
(N. Motamedi, IMT Nord Europe).

A classifier trained on real images of some classes is extended to new classes from clean renderings
of their geometry (fonts, exact shapes, emoji silhouettes). No real sample of a new class is used and
no parameter of the model is updated.

Everything needed to repeat the experiments is in this repository: the code, the rendered animal
templates, and the raw results of all 159 runs reported in the paper.

## Content

| item | content |
|---|---|
| `geometry_to_weights.py` | one experiment: training of the backbone, geometric descriptors, all methods and references |
| `run_paper.py` | main protocol (4 settings x 5 class splits x 3 seeds = 60 runs) |
| `run_extended.py` | additional experiments (number of known classes, number of fonts, ResNet-18, embeddings), 99 runs |
| `make_templates.py` | builds the animal templates from the emoji fonts of the operating system |
| `templates/` | the animal templates used in the paper (output of `make_templates.py` on Windows 11) |
| `gen_tables.py` | writes every table of the paper (and `numbers.json`) from the raw results |
| `make_figures_paper.py` | draws every figure of the paper from the raw results |
| `make_figures_ext.py` | figures of the additional experiments and feature-space maps |
| `text_statistics.py` | prints the remaining values quoted in the text |
| `figure_overview/` | LaTeX source of Fig. 1 |
| `results_paper.zip` | raw results of the 60 runs of the main protocol (`results.json`, csv, logs per run) |
| `results_ext.zip` | raw results of the 99 additional runs, their summary tables, and the feature embeddings of the fixed splits |

## Data

MNIST, EMNIST (letters and balanced) and QuickDraw are public datasets. They are downloaded
automatically by `geometry_to_weights.py` the first time it runs (into `data/`).

The digit and letter renderings are produced at run time from the fonts installed on the machine
(40 fonts drawn at random among the usable ones). The fonts themselves cannot be redistributed, so
results with other fonts can differ slightly. The animal templates are provided in `templates/`.

## Install

```
pip install -r requirements.txt
```

Python 3.10, PyTorch 2 and one GPU were used (NVIDIA RTX A4000). `transformers` is only needed for
the CLIP baselines.

## Reproduce the tables and figures from the stored results (no GPU needed)

```
unzip results_paper.zip
unzip results_ext.zip
python gen_tables.py         --paper results_paper --ext results_ext --out paper_tables
python make_figures_paper.py --paper results_paper --ext results_ext --out paper_figures
python text_statistics.py    --paper results_paper --ext results_ext > text_statistics.txt
```

Output of `gen_tables.py` and the table of the manuscript it reproduces

| File | Content |
|---|---|
| `tab_main.tex` | harmonic mean H of all methods on the four settings |
| `tab_known_missing.tex` | accuracy on known and on added classes |
| `tab_fidelity.tex` | cosine between each prototype and the oracle prototype |
| `tab_learned.tex` | paired differences of GS, Mix, Ridge and Meta against GI |
| `tab_r2.tex` | two-factor analysis (fidelity and separability) |
| `tab_known_classes.tex` | effect of the number of known classes K |
| `tab_backbones.tex` | small CNN against ResNet-18 |
| `tab_fonts.tex` | effect of the number of fonts (appendix) |
| `tab_hparams.tex` | hyperparameters selected by cross-validation (appendix) |
| `tab_splits.tex` | results per split (appendix) |

Every number quoted in the text is also written to `numbers.json`. The bodies of the ten tables
generated from the stored results are identical to those printed in the manuscript.

## Repeat the experiments

```
python run_paper.py          # main protocol, 60 runs
python run_extended.py       # additional experiments, 99 runs (reuses the backbones of run_paper.py)
python run_paper.py --quick  # one run per setting, for a quick check
```

A single experiment:

```
python geometry_to_weights.py --dataset emnist --missing A,J,D,M
python geometry_to_weights.py --dataset quickdraw --missing triangle,hexagon
python geometry_to_weights.py --dataset emnist_balanced --missing A,J,D,M --known-subset 16
python geometry_to_weights.py --dataset mnist --missing 3,7 --arch resnet18
```

To rebuild the animal templates instead of using the ones provided: `python make_templates.py`
(requires the Segoe UI Emoji and Segoe UI Symbol fonts of Windows).

## Licence

MIT (see `LICENSE`).
