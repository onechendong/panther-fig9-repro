# PANTHER reproduction

Reproduction of the training-accuracy and energy results of *PANTHER: A Programmable Architecture for Neural Network Training Harnessing Energy-efficient ReRAM* (Ankit et al., IEEE Transactions on Computers 69(8), 2020, doi:10.1109/TC.2020.2998456):

| Paper result | What is reproduced | Where |
|---|---|---|
| Fig. 9: bit-sliced weights, saturation and Top-5 accuracy vs CRS interval | all 16 runs (3/4/5/6 bits per slice x CRS every 64/1,024/4,096/50,048 examples) + float baseline, VGG-16 / CIFAR-100, 78,200 steps | `fig9_pilot/` |
| Sec. 7.8: ReRAM endurance (paper assumes 5 % conductance change per batch) | measured per-slice cell writes during a full 5-bit, CRS 1,024 run | `fig9_pilot/count_writes.py`, `fig9_pilot/plot_endurance.py` |
| Fig. 11 / 12: per-layer energy vs Base(digital), Base(mvm), Base(opa/mvm) | PUMA simulator runs for every Table 4 layer, recomputed and plotted | `fig11/` |
| Fig. 14(b): energy-efficiency ratio of Variant #2 / #3 vs batch size | the curve's form (1 + c / batch) and its constant, against our constants | `fig11/fig14b.py` |

## Layout

```
fig9_pilot/   PyTorch reimplementation of the authors' TensorFlow simulator, training, Colab batch runner, plots
fig11/        PUMA compiler + simulator pipeline (Colab CPU), energy recompute, plots
colab_resume.sh   start or resume the current Colab job after a runtime is recycled
puma_repro/   early Docker attempt at the PUMA MLP simulation (kept for reference)
data/author_fig9/paper_fig9_digitized.json   the paper's Fig. 9 curves digitized from the figure
data/fig11/paper_fig12_digitized.json        the paper's Fig. 12 bars digitized from the figure
data/endurance/writes_b5_crs1024.json       per-slice cell-write counts of the full 5-bit, CRS 1,024 run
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

`--paper` overlays the curves digitized from the paper's figure (`digitize_fig9.py`); `--author` overlays the authors' per-step logs from puma-tensorflow commit `9ff475e` (`extractedsimulationdata/`, removed at HEAD). Our saturation curves are drawn as an 8-point (4,000-step) moving mean (`--smooth`, 1 = raw): a logged value averages only ~6 samples of its 500-step window, at CRS phases that drift between windows, which shows up as a saw-tooth that the authors' per-step logs do not have. Accuracy is drawn as logged (full 500-step means).

### Result

Top-5 training accuracy at step 78,000, authors' log (`9ff475e`, 500-step mean) / ours:

| bits | CRS 64 | CRS 1,024 | CRS 4,096 | CRS 50,048 |
|---|---|---|---|---|
| 3 | 6.1 / 6.1 | 6.2 / 6.1 | 6.1 / 6.1 | 6.5 / 6.8 |
| 4 | 98.7 / 98.7 | 25.9 / 25.5 | 8.9 / 9.0 | **8.5 / 14.6** |
| 5 | 98.6 / 98.7 | 98.3 / 98.4 | 88.4 / 88.5 | 47.2 / 46.5 |
| 6 | 98.7 / 98.7 | 98.8 / 98.6 | 98.4 / 98.5 | 87.0 / 86.9 |

Float baseline: Top-1 85.4 %, Top-5 98.7 %. It is drawn in every accuracy panel; at CRS 50,048 it shows that 6 bits stop at 87 % because of the long CRS interval, not because of the model. Saturation after step 50k matches within 0.1 percentage points for 4/5/6 bits (3 bits: within 1.2).

The one outlier, 4 bits at CRS 50,048, is a configuration at a tipping point; it agrees in kind (training fails, against 87 % for 6 bits), not in value. Three seeds of the same code, against the authors' run:

| run | Top-5 @ 20k | @ 40k | @ 78k | Slice 0-3 saturation after 50k |
|---|---|---|---|---|
| authors (`9ff475e`) | 11.8 | 8.9 | 8.5 | 12.7 % |
| seed 0 | 20.0 | 15.3 | 14.6 | 10.3 % |
| seed 2 | 19.0 | 14.7 | 23.4 | 7.9 % |
| seed 1 | 18.6 | 23.5 | 29.3 | 7.7 % |

- The seed spread (14.6 - 29.3) is larger than any gap between us and the authors in the other 15 configurations (at most 0.7, Top-5 at 78k), so the code is not the cause.
- Across the four runs, more saturation goes with lower accuracy. With 4 bits a slice holds few updates and CRS clears it only every 782 batches, so slices fill up between resolves; a saturated cell drops its share of the update, the weights learn less, and the next window saturates more. Small differences before step 20k are amplified.
- The authors' run is the most saturated of the four and lies outside our three seeds. Whether it is an unlucky draw or an unpublished setting that raises saturation slightly cannot be told apart with three seeds.

## Fig. 11 / 12

### Pipeline (Colab CPU)

1. `fig11/toolchain.sh`: builds the PUMA compiler ([illinois-impact/puma-compiler](https://github.com/illinois-impact/puma-compiler) `7c72869`) and simulator ([Aayush-Ankit/puma-simulator](https://github.com/Aayush-Ankit/puma-simulator) `training` branch @ `244e5c7`) with a Python 2.7 env.
2. `fig11/sim_mlp.sh`, `fig11/sim_conv.sh`, `fig11/sim_layers.sh`: simulate each layer of paper Table 4 with the authors' constant sets `panther`, `digital`, `cmosOP`, plus `digital104` (CMOS MVM energy at Fig. 1's 10.4x instead of the shipped 4.17x). Conv layers are simulated at batch 1, 2 (and 4, 16 as a check) and extrapolated linearly to the E x F output positions of Table 4. Each finished sim is saved to Drive at once (`save_one.sh`).
3. `fig11/recompute.py`: recomputes energy from access counts x pJ per access, with three gates (recompute == simulator; `digital104` from `digital` counts == simulated; batch-linear extrapolation predicts batch 4/16 within 1 %), and fits the unpublished Base(mvm) serial read/write cost to the paper's Fig. 12. `--no-leakage` gives dynamic energy only; `--json` writes the bars. Reads Drive by default; `--root data/fig11/sim` reads a local copy (Drive's on-demand download can stall a read).
4. `fig11/digitize_fig12.py`: reads every bar of the paper's Fig. 12 image (`images/fig12.png`) segment by segment into `data/fig11/paper_fig12_digitized.json` (y from the 10 gridlines, residual 0.05 px; one pixel = 0.03 units; bars the paper cuts at 4.5 are flagged).
5. `fig11/plot.py BARS.json fig11.png [--batch 64] [--paper data/fig11/paper_fig12_digitized.json]`: the paper's layout; `--batch 64` amortizes the read/write over a mini-batch (Fig. 12); `--paper` marks each bar's paper total.

### How the unpublished parts are validated

PANTHER and Base(digital) have no fitted parameter. Base(mvm) and Base(opa/mvm) have one, the serial read/write energy per 128 x 128 crossbar block, which the public configs do not contain. The paper's only per-bar data is the Fig. 12 image (the image printed as Fig. 11 is the same picture), so:

1. Fit the constant on Fig. 12 alone, and only on the segment it controls: the blue read/write segments of the 10 Base(mvm) bars tall enough to read (>= 0.1). Result 3.08 uJ per block (106x the shipped crossbar read + write). 9 of the 10 segments land within 0.05 of the paper; Dense15 is 0.37 vs 0.48 (its Table 4 size differs from the authors' benchmark, below).
2. Check every other Fig. 12 segment and total, which the fit does not touch.
3. Draw Fig. 11 with the same constant and check it against the numbers the paper's text gives for Fig. 11 (SGD, batch 1), also not used in the fit.

### Result (dynamic energy, normalized to PANTHER)

| Check | Ours | Paper | Used in fit |
|---|---|---|---|
| Fig. 12 read/write segments | within 0.05 for 9 of 10 bars | image | yes |
| Fig. 12 Base(mvm) totals, MLP L1 / L2-4 | 2.20 / 1.67 | 2.15 / 1.58 | no |
| Fig. 12 Base(mvm) totals, VGG conv | 1.17 - 1.62, each within 0.07 | 1.13 - 1.61 | no |
| Fig. 12 Base(mvm) totals, VGG FC (Dense14-16) | 1.66 / 1.50 / 1.66 | 1.64 / 1.61 / 1.67 | no |
| Fig. 12 Our Design segments | OPA within 0.03, MTVM 0.07, MVM 0.10 (first layers), Other 0.14 (MLP) | image | no |
| Fig. 11 text, Base(digital), all layers | 7.00 - 8.05x | 7.01 - 8.02x | no |
| Fig. 11 text, Base(mvm), FC layers | 32.5 - 54.8x (Dense15: 24.9x) | 31.03 - 54.21x | no |
| Fig. 11 text, Base(mvm), conv layers | 1.30 - 30.4x | 1.47 - 31.56x | no |
| Batch 1,024 | 1.15 - 1.21x; first layers 1.37 - 1.42x | ~1.18x | no |

Remaining differences:

- Base(opa/mvm): the paper's OPA segment is larger than Base(mvm)'s in some conv layers (L1 +0.37, L10/L11 +0.20, L13 +0.82) and equal in the FC layers. Our hypothesis (CMOS OPA scaled by the 7.3 ReRAM/CMOS ratio) gives no such increase; the mechanism is not described in the paper and is unresolved.
- Other segment: the paper's is larger in Base(digital) for the MLP and VGG L1-L5 (0.54 - 0.85 vs 0.08 - 0.25) and in Our Design for the MLP (0.20 vs 0.07). These Base(digital) bars are cut at 4.5 in the paper, so their totals cannot be checked; the 7 - 8x range from the text agrees.
- First layers at batch 1,024 stay above ~1.18x: without MTVM, the read/write and CMOS OPA make up a larger share of the layer.

## Sec. 7.8: endurance

`fig9_pilot/count_writes.py` trains exactly like `train_author.py` and counts, per slice, every cell whose digit changes (updates and carry resolution). The full 5-bit, CRS 1,024 run reproduces the training log of the plain run row for row (all 157 logged rows equal except wall time). `fig9_pilot/plot_endurance.py` turns the counts into a lifetime under the paper's workload (endurance 1e9 writes; 1,000 trainings a year x 100 epochs x 1M examples, batch 64; lifetime halved for failed trainings):

| slice (0 = LSB) | 0 | 1 | 2 | 3 | 4 | 5 | 6-7 |
|---|---|---|---|---|---|---|---|
| mean conductance change per batch | 4.66 % | 4.18 % | 3.11 % | 1.74 % | 0.60 % | 0.07 % | < 0.01 % |
| cells written per batch (incl. CRS) | 80 % | 74 % | 59 % | 37 % | 16 % | 2.7 % | < 0.3 % |
| lifetime, wear = conductance change (paper's rule) | 6.9 y | 7.7 y | 10.3 y | 18 y | 53 y | 470 y | > 8,000 y |
| lifetime, every write is one cycle | 0.40 y | 0.43 y | 0.54 y | 0.87 y | 2.0 y | 12 y | > 120 y |

- The paper's 5 % per batch matches the most-written slice (4.66 %), and its rule gives 6.9 years against the paper's "about 6".
- If every write costs one endurance cycle, slices 0-3 last under a year: the low slices the paper flags as the weak point ("redundancy in low slices") limit the chip. The paper's rule, wear in proportion to the conductance change, is its assumption; it gives no source for it.
- The run uses the authors' public setting (5 bits in every slice); the paper's text slices 32-bit weights as 44466555.

## Fig. 14(b): Variant #2 vs #3 energy

`fig11/fig14b.py` digitizes the paper's Fig. 14(b). The curve is 1 + c / batch with c = 2,273 at all eight batch sizes from 64 to 8,192 (each point's c within 2,240 - 2,318): Variant #3 pays one commit per batch (read the third crossbar copy, write the two working copies) worth about 2,273 examples of outer-product updates. Our constants predict a smaller c: OPA per example per 128 x 128 block from the simulator (11.37 nJ) and the read/write constant fitted to Fig. 12 (3,083 nJ per block) give c = 271 (one read + write) or 542 (two writes), 8.4x or 4.2x below the paper. The form is reproduced; the commit cost is not, and the paper does not state it. Fig. 14(a) (storage density) and Fig. 13 (execution time per phase) are not reproduced: they need an area model and a per-phase cycle count that the public simulator does not report.

## Settings inferred, not stated by the authors

Reported as inferred and validated against the paper, never as the authors' settings:

- Fig. 9 uses the authors' saturation statistic (float16 tensor size, above).
- Fig. 11 energies are dynamic only: with leakage, Dense15 (66 tiles) drops to 5.6x vs Base(digital), outside the paper's range; without, every layer falls inside it.
- Base(digital) uses Fig. 1's 10.4x CMOS/ReRAM MVM energy ratio; the shipped constants use 4.17x and give only 3.3 - 3.6x.
- Base(mvm) read/write: one constant per crossbar block, fitted to the paper's Fig. 12 read/write segments (above).
- First layer of each network (MLP L1, VGG L1) has no MTVM: there is no error to propagate to the input. The paper's Fig. 12 draws no MTVM there; the authors' single-layer benchmarks always run it, so `recompute.py` removes that segment (its buffer traffic stays in Other). This moves VGG L1 Base(mvm) from 1.17x to 1.37x (paper 1.30x) and MLP L1 to 2.20x (paper 2.15x).
- Conv2 input channels C = 32 as Table 4 states (its weight size, 0.035 MB = 32 x 64 x 9 x 2 B, agrees), although VGG-16's Conv1 outputs 64.

## Discrepancies found in the paper

- The image printed as Fig. 11 equals Fig. 12 and matches batch-64 energies, not the SGD text (31 - 54x for FC layers).
- PANTHER MVM energy +12.8 % over ReRAM MVM in the simulator constants, +17.5 % in the text.
- Text says 32-bit weights with slicing 44466555; the public simulator and configs use 16-bit weights, 2 bits x 8 slices.
- Dense15 / Dense16 of Table 4 (4096 x 4096, 4096 x 100) differ from the authors' benchmarks (4096 x 512, 4096 x 10).
- CRS interval: Fig. 9 titles count examples, the text counts steps; the authors' code counts batches of 64 (= examples / 64).
