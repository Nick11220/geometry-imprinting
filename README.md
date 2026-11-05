# Geometry imprinting

Code and results for the paper
**"How many real samples is a shape worth? Training-free addition of unseen classes from rendered geometry"**
(N. Motamedi, IMT Nord Europe, submitted to *Pattern Recognition Letters*).

A classifier trained on some classes is extended to new classes using only clean renderings of their geometry
(fonts, mathematical shapes, emoji silhouettes). No real sample of the new class, no retraining, no forgetting.

## Install
```
pip install -r requirements.txt
```

## Reproduce
```
python make_templates.py          # emoji silhouettes for the QuickDraw animals (uses the system emoji font)
python run_paper.py               # 4 settings x 5 splits x 3 seeds = 60 runs, then tables and figures
python run_paper.py --quick       # 1 run per setting (about 15 minutes)
python make_figures.py results_paper figures   # after unzipping results_paper.zip
```
Single experiments:
```
python geometry_to_weights.py --dataset emnist --missing A,J,D,M
python geometry_to_weights.py --dataset quickdraw --missing triangle,hexagon
```
MNIST, EMNIST and QuickDraw are downloaded automatically.
Results depend slightly on the fonts installed on the machine (the paper used Windows 11 system fonts).

## Content
| file | role |
|---|---|
| `geometry_to_weights.py` | one experiment: base training, geometric descriptors, all methods and baselines |
| `run_paper.py` | runs all experiments of the paper and aggregates them |
| `make_templates.py` | builds animal templates from emoji fonts |
| `make_figures.py` | figures of the paper from `results_paper/` |
| `results_paper.zip` | raw results of the 60 runs (json, csv, logs) and tables, unzip to `results_paper/` |

## Citation
To be added after publication.
