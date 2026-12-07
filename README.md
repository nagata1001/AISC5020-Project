# Fashion-MNIST Knowledge Distillation

We study how distillation temperature, teacher weight and temperature-squared scaling affect accuracy, negative log-likelihood (NLL) and calibration. The [report](report/g24-report/main.pdf) includes the derivations, a synthetic experiment with known class probabilities, and results from 30 Fashion-MNIST runs.

## Reproduce the analysis

Run these commands from the repository root. Training used Windows 11, Python 3.12.16, CPU PyTorch 2.5.1, torchvision 0.20.1 and NumPy 2.0.2. The synthetic and plotting scripts also use SciPy and Matplotlib.

~~~powershell
conda create -n aisc5020 python=3.12 -y
conda activate aisc5020
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.0.2 scipy matplotlib
python -m src.gradient_check --output results/gradient_check.csv
python -m src.analyze_results
python -m src.synthetic
~~~

The analysis reads saved validation and test logits to generate paired differences, test-image bootstrap intervals, teacher subgroups and figures. The synthetic experiment uses a three-class Gaussian mixture, a softmax regression student, and oracle and overconfident teachers, with 50 repetitions per setting. See the [image results](results/analysis/summary.json), [synthetic results](results/synthetic/summary.json) and [figures](reports/figures/).

To evaluate the saved checkpoints directly, first download the dataset. The evaluation script checks the validation logits before writing test predictions for each model.

~~~powershell
python -m src.data --download
python -m src.evaluate_test
~~~

## Training protocol

Fashion-MNIST has ten classes of 28-by-28 grayscale images. The fixed stratified split (seed 2026) reserves 600 images per class for validation and leaves 54,000 training images. Training uses the training subset mean (0.28600445) and standard deviation (0.35301167), with no augmentation. The teacher and student CNNs have 110,474 and 5,130 trainable parameters, respectively.

The loss weights hard-label cross-entropy by (1 - alpha) and teacher-to-student KL divergence by alpha times T squared. The ablation drops the T-squared factor. Label smoothing uses (1 - epsilon) times the one-hot label plus epsilon divided by the number of classes. ECE uses 15 equal-width confidence bins over the full prediction set.

Each model trains for 20 epochs with Adam, learning rate 0.001 and batch size 128. The lowest validation NLL determines the checkpoint. The examples below use seed 0. For seeds 1 and 2, change both the seed argument and the teacher checkpoint path.

```powershell
python -m src.train --mode teacher --epochs 20 --seed 0
```
```powershell
python -m src.train --mode student --epochs 20 --seed 0
```
```powershell
python -m src.train --mode label_smoothing --label-smoothing 0.1 --epochs 20 --seed 0
```
```powershell
python -m src.train `
  --mode kd `
  --epochs 20 `
  --seed 0 `
  --temperature 1 `
  --alpha 0.5 `
  --teacher-checkpoint results/training/teacher_seed0/best.pt
```
```powershell
python -m src.train `
  --mode kd `
  --epochs 20 `
  --seed 0 `
  --temperature 4 `
  --alpha 0.5 `
  --no-temperature-square `
  --teacher-checkpoint results/training/teacher_seed0/best.pt
```

The ten configurations below were trained for each of the three seeds. In the temperature sweep, vary T over 1, 2, 4 and 8 at alpha = 0.5. In the weight sweep, use the selected temperature and vary alpha over 0.25, 0.5 and 0.75. The early smoke run is excluded. Each formal run stores its checkpoint, training history and validation predictions under results/training/. Teacher directories also contain cached training logits. Re-running a configuration writes to the same output paths.

## Validation and test results

Validation entries are means and sample standard deviations across seeds. ECE is reported as a fraction. Mean validation NLL selected T = 1 first and alpha = 0.75 second.

| Configuration | Accuracy (%) | NLL | ECE |
| --- | ---: | ---: | ---: |
| Teacher | 91.29 +/- 0.05 | 0.236461 +/- 0.004179 | 0.010657 +/- 0.002423 |
| Student | 82.74 +/- 0.18 | 0.485563 +/- 0.011931 | 0.034017 +/- 0.006485 |
| Label smoothing, `epsilon=0.1` | 82.56 +/- 0.17 | 0.579454 +/- 0.011534 | 0.124912 +/- 0.010238 |
| KD, `T=1`, `alpha=0.5`, `T^2` | 82.73 +/- 0.24 | **0.475871 +/- 0.005616** | 0.028032 +/- 0.005480 |
| KD, `T=2`, `alpha=0.5`, `T^2` | 82.19 +/- 1.06 | 0.489039 +/- 0.025699 | **0.018864 +/- 0.004207** |
| KD, `T=4`, `alpha=0.5`, `T^2` | 81.44 +/- 0.24 | 0.513476 +/- 0.008653 | 0.027911 +/- 0.001785 |
| KD, `T=8`, `alpha=0.5`, `T^2` | 80.85 +/- 0.60 | 0.518889 +/- 0.003229 | 0.026155 +/- 0.005005 |
| KD, `T=4`, `alpha=0.5`, no `T^2` | 82.38 +/- 0.69 | 0.488201 +/- 0.016122 | 0.014968 +/- 0.002253 |
| KD, `T=1`, `alpha=0.25`, `T^2` | **82.81 +/- 0.17** | 0.476092 +/- 0.008208 | 0.029360 +/- 0.005067 |
| KD, `T=1`, `alpha=0.75`, `T^2` | 82.70 +/- 0.23 | **0.474675 +/- 0.002762** | **0.025440 +/- 0.003363** |

After selection, all 30 checkpoints were evaluated on the official 10,000-image test set. The selected student achieved 81.62% accuracy versus 81.74% for the label-only student. Test NLL fell by 0.0085 and mean ECE fell from 3.03% to 2.20%. [Per-run test metrics](results/test/test_metrics.csv)

## Implementation and report

The src directory contains data loaders, CNN definitions, losses, metrics, gradient checks and training. The three analysis entry points are evaluate_test.py, analyze_results.py and synthetic.py. The project plan identifies the [official PyTorch distillation tutorial](https://github.com/pytorch/tutorials/blob/5277794075fd393cf24f139ac978f96bc06b5aa3/beginner_source/knowledge_distillation_tutorial.py) and [MNIST example](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/mnist/main.py) as structural references for teacher/student training and data loading. The linked revisions are pinned. The project uses a stratified validation split, training-only normalization, validation-NLL checkpoint selection and same-seed teacher-logit caching.

To rebuild the [report source](report/g24-report/main.tex), run the following command from report/g24-report/.

~~~sh
latexmk -pdf main.tex
~~~
