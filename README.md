# PANTHER reproduction

Reproduction of the training-accuracy and energy results of *PANTHER: A Programmable Architecture for Neural Network Training Harnessing Energy-efficient ReRAM* (Ankit et al., IEEE Transactions on Computers 69(8), 2020, doi:10.1109/TC.2020.2998456):

| Paper result | What is reproduced | Where |
|---|---|---|
| Fig. 9: bit-sliced weights, saturation and Top-5 accuracy vs CRS interval | all 16 runs (3/4/5/6 bits per slice x CRS every 64/1,024/4,096/50,048 examples) + float baseline, VGG-16 / CIFAR-100, 78,200 steps | `fig9_pilot/` |
| Sec. 7.8: ReRAM endurance (paper assumes 5 % conductance change per batch) | measured per-slice cell writes during a full 5-bit, CRS 1,024 run | `fig9_pilot/count_writes.py` |
| Fig. 11 / 12: per-layer energy vs Base(digital), Base(mvm), Base(opa/mvm) | PUMA simulator runs for every Table 4 layer, recomputed and plotted | `fig11/` |

## Layout

```
fig9_pilot/   PyTorch reimplementation of the authors' TensorFlow simulator, training, Colab batch runner, plots
fig11/        PUMA compiler + simulator pipeline (Colab CPU), energy recompute, plots
colab_resume.sh   start or resume the current Colab job after a runtime is recycled
puma_repro/   early Docker attempt at the PUMA MLP simulation (kept for reference)
data/author_fig9/paper_fig9_digitized.json   the paper's Fig. 9 curves digitized from the figure
```

## Fig. 9

### Model

`fig9_pilot/author.py` reimplements the authors' public simulator ([Aayush-Ankit/puma-tensorflow](https://github.com/Aayush-Ankit/puma-tensorflow)) in PyTorch: weights stay in float, and the sliced storage only filters the gradient. The raw gradient is added slice by slice (8 slices, 2 value bits each = 16-bit weights as in the repo), the part that saturates a slice is lost, and carry resolution (CRS) rewrites the slices from the current weights every CRS interval. Training: Adam, lr 1e-4, batch 64, 78,200 steps (100 epochs). `fig9_pilot/test_author*.py` check the filter against hand-derived cases and against the integer version it replaced.

Saturation is reported two ways: over all tensors (`saturated`) and with the authors' statistic (`saturated_author`). The authors count tensor size with `tf.size(..., out_type=tf.float16)`, which overflows above 65,504 elements, so large tensors contribute 0; the paper's curves match this statistic.

### Run

```sh
pip install -r requirements.txt
# CIFAR-100 (python version) under DATA_DIR/cifar-100-python
python fig9_pilot/train_author.py DATA_DIR --out runs/b4_crs1024 --bits 4 --crs 1024
python fig9_pilot/train_author.py DATA_DIR --out runs/float --bits float
```

Re-running the same command resumes from the checkpoint; data order and dropout depend only on (seed, step), so a resumed run equals an uninterrupted one. A run takes about 2.2 h on an NVIDIA L4.

On Colab, `fig9_pilot/colab_batch.py` runs several configs in sequence and mirrors each run to Google Drive; run names are `b<bits>_crs<examples>[_s<seed>][_writes]` (`_writes` = `count_writes.py`). `colab_resume.sh` restarts the batch on a fresh runtime from the Drive checkpoints.

### Plot

```sh
python fig9_pilot/plot_fig9.py RUNS_DIR fig9.png --float RUN_DIR_OF_FLOAT \
    --paper data/author_fig9/paper_fig9_digitized.json   # or --author DIR for the authors' raw logs
```

`--paper` overlays the curves digitized from the paper's figure (`digitize_fig9.py`); `--author` overlays the authors' per-step logs from puma-tensorflow commit `9ff475e` (`extractedsimulationdata/`, removed at HEAD).

### Result

Top-5 training accuracy at step 78,000, authors' log (`9ff475e`, 500-step mean) / ours:

| bits | CRS 64 | CRS 1,024 | CRS 4,096 | CRS 50,048 |
|---|---|---|---|---|
| 3 | 6.1 / 6.1 | 6.2 / 6.1 | 6.1 / 6.1 | 6.5 / 6.8 |
| 4 | 98.7 / 98.7 | 25.9 / 25.5 | 8.9 / 9.0 | **8.5 / 14.6** |
| 5 | 98.6 / 98.7 | 98.3 / 98.4 | 88.4 / 88.5 | 47.2 / 46.5 |
| 6 | 98.7 / 98.7 | 98.8 / 98.6 | 98.4 / 98.5 | 87.0 / 86.9 |

Float baseline: Top-1 85.4 %, Top-5 98.7 %. Saturation after step 50k matches within 0.1 percentage points for 4/5/6 bits (3 bits: within 1.2). The one outlier, 4 bits at CRS 50,048, sits at a tipping point (the authors' run collapses near step 15k, ours does not); reruns with seeds 1 and 2 test whether it is seed variance.

## Fig. 11 / 12

### Pipeline (Colab CPU)

1. `fig11/toolchain.sh`: builds the PUMA compiler ([illinois-impact/puma-compiler](https://github.com/illinois-impact/puma-compiler) `7c72869`) and simulator ([Aayush-Ankit/puma-simulator](https://github.com/Aayush-Ankit/puma-simulator) `training` branch @ `244e5c7`) with a Python 2.7 env.
2. `fig11/sim_mlp.sh`, `fig11/sim_conv.sh`, `fig11/sim_layers.sh`: simulate each layer of paper Table 4 with the authors' constant sets `panther`, `digital`, `cmosOP`, plus `digital104` (CMOS MVM energy at Fig. 1's 10.4x instead of the shipped 4.17x). Conv layers are simulated at batch 1, 2 (and 4, 16 as a check) and extrapolated linearly to the E x F output positions of Table 4. Each finished sim is saved to Drive at once (`save_one.sh`).
3. `fig11/recompute.py`: recomputes energy from access counts x pJ per access, with three gates (recompute == simulator; `digital104` from `digital` counts == simulated; batch-linear extrapolation predicts batch 4/16 within 1 %), and fits the unpublished Base(mvm) serial read/write cost. `--no-leakage` gives dynamic energy only; `--json` writes the bars.
4. `fig11/plot.py BARS.json fig11.png [--batch 64]`: the paper's layout; `--batch 64` amortizes the read/write over a mini-batch (Fig. 12).

### Result (dynamic energy, normalized to PANTHER)

| Comparison | Ours | Paper |
|---|---|---|
| Base(digital), all layers | 7.00 - 8.07x | 7.01 - 8.02x |
| Base(mvm), FC layers (SGD) | 32 - 43x (fitted, inferred) | 31.03 - 54.21x |
| Base(mvm), conv layers (SGD) | 1.21 - 39x (fitted, inferred) | 1.47 - 31.56x |
| Fig. 12, batch 64, FC / conv | 1.61 - 1.82x / 1.17 - 1.75x | 1.61 - 2.16x / 1.18 - 1.63x |
| Batch 1,024 (read/write amortized) | 1.13 - 1.18x | ~1.18x |

Base(digital) and PANTHER come straight from the simulator. The serial read/write cost behind Base(mvm) and Base(opa/mvm) is not in the public configs: one constant per 128 x 128 block (4.0 uJ, 138x the shipped crossbar read + write constants) is fitted to the paper's SGD ranges, and the Fig. 12 and batch-1,024 rows are checks it was not fitted to.

## Settings inferred, not stated by the authors

Reported as inferred and validated against the paper, never as the authors' settings:

- Fig. 9 uses the authors' saturation statistic (float16 tensor size, above).
- Fig. 11 energies are dynamic only: with leakage, Dense15 (66 tiles) drops to 5.6x vs Base(digital), outside the paper's range; without, every layer falls inside it.
- Base(digital) uses Fig. 1's 10.4x CMOS/ReRAM MVM energy ratio; the shipped constants use 4.17x and give only 3.3 - 3.6x.
- Base(mvm) read/write: one fitted constant per crossbar block (above).
- Conv2 input channels C = 32 as Table 4 states (its weight size, 0.035 MB = 32 x 64 x 9 x 2 B, agrees), although VGG-16's Conv1 outputs 64.

## Discrepancies found in the paper

- The image printed as Fig. 11 equals Fig. 12 and matches batch-64 energies, not the SGD text (31 - 54x for FC layers).
- PANTHER MVM energy +12.8 % over ReRAM MVM in the simulator constants, +17.5 % in the text.
- Text says 32-bit weights with slicing 44466555; the public simulator and configs use 16-bit weights, 2 bits x 8 slices.
- Dense15 / Dense16 of Table 4 (4096 x 4096, 4096 x 100) differ from the authors' benchmarks (4096 x 512, 4096 x 10).
- CRS interval: Fig. 9 titles count examples, the text counts steps; the authors' code counts batches of 64 (= examples / 64).
