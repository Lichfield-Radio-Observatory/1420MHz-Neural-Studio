# hi_rfi_clean – neural-network RFI removal for hydrogen-line data – V1.2_121226 (hi_rfi_clean V1.1_121226)

A ready-to-use routine that finds and removes radio-frequency interference (RFI) in
21 cm hydrogen-line drift scans. It reads and writes **ezCol** files (Easy Radio
Astronomy / ezRA), and it can also be called from Python on any time × frequency
array of spectra.

It was trained on Ptarmigan Array (LRO-H1) data from January–November 2024.

## Install

You need Python 3.8+ with **numpy** and **scipy**; **matplotlib** is optional and only used for
the diagnostic plots. PyTorch is *not* needed to use it: the trained network runs in plain numpy.

```
pip install numpy scipy matplotlib
```

Keep `hi_rfi_clean.py` and `rfi_unet_weights.npz` in the same folder.

On Windows you can instead double-click **`Install requirements.bat`** once.

## The program (GUI)

Double-click **`HI RFI Cleaner.bat`** (or run `python hi_rfi_gui.py`). It has four tabs:

* **Clean files** – add ezCol files or a whole folder, choose an output folder, press *Clean files*.
  You can use the model's calibrated threshold or set your own with a slider.
* **Review & teach** – open one file and see three panels: the waterfall before cleaning, the
  network's RFI probability (flags outlined in cyan) and the result. Zoom in with the toolbar.
  If the network missed interference, choose *Drag a box: missed interference* and drag a box round
  it. If it flagged something that is not interference (hydrogen, a gain jump), choose *Drag a box:
  NOT interference*. Each box is a **mark**: it is stored in the model together with the data under
  it. Marks are the network's experience.
* **Train** – continue training the current model, or train a new one. It can learn from new data
  folders (synthetic interference is injected), from your marks, or from both. Training runs in
  the background with a live chart, and *Stop* keeps what was learnt so far. The result is saved as
  a **new** model file in `models/` and opened, so earlier models are never overwritten.
  Training needs PyTorch (`pip install torch`); cleaning and reviewing don't.
* **Model** – what the current model has learnt: training history, files seen, marks, replay
  memory and a validation chart across all sessions. You can rename it, add notes and export it
  for C++.

## The model file (.hirfi) – saving and moving what the network has learnt

Everything the network knows is kept in **one `.hirfi` file**. The program opens
`models/LRO-H1_default.hirfi` the first time and remembers the last model you used after that.
A `.hirfi` file is a ZIP archive (rename it to `.zip` to look inside):

| Part | What it is |
|---|---|
| `manifest.json` | name, notes, architecture, calibrated threshold, every training session (date, steps, data, validation scores), files seen |
| `weights.npz` | weights for cleaning (numpy only) |
| `model.pt` | PyTorch state, for continuing training |
| `train_log.json` | loss / recall / precision through every session |
| `experience/marks.json` + `marks.npz` | your marks **and the data under them**, so they can be learnt on any computer |
| `replay.npz` | replay memory: 64 real data segments it was trained on. Later training mixes these back in so the network keeps its old skills, even on a computer without the original data |
| `weights.bin` | the same weights for the C++ library |

To use the network somewhere else, copy the `.hirfi` file and open it there: *Open model…* in the
program, or `python hi_rfi_clean.py --model my.hirfi …` on the command line. It carries on
exactly where it left off, including continued training.

Tested: in a 200-step "learn my marks" session, flags inside a *missed interference* box went from
1.7% to 14.6% of pixels. The probability inside a *not interference* box fell, and the false-flag
rate on held-out data stayed low (0.030% → 0.041%). Teaching with only a few marks over many steps
can make a model worse at other things, so check the Model tab and the validation scores after
each session; if a new model is worse, open the previous file again.

## Use

Clean a whole folder of ezCol files:

```
python hi_rfi_clean.py D:\LRO-H1-test-data\data -o D:\LRO-H1-cleaned
```

Clean one file, flagging more aggressively and dropping wrecked spectra:

```
python hi_rfi_clean.py myscan.txt -o cleaned --threshold 0.3 --drop-bad
```

| Option | Meaning | Default |
|---|---|---|
| `-o DIR` | output folder | `rfi_cleaned` |
| `--threshold P` | RFI probability needed to flag a pixel (lower = more aggressive) | 0.80 (calibrated, stored with the weights) |
| `--window N` | running-median length (spectra) used as the sky model | 21 |
| `--drop-bad` | leave out spectra that are mostly RFI instead of repairing them | off |
| `--bad-fraction F` | fraction of flagged channels that makes a whole spectrum "bad" | 0.08 |
| `--no-plots` | skip the PNG diagnostics | off |
| `--classical` | also report the classical 6σ flagger's flag rate, for comparison | off |

### What you get (per input file)

| File | Contents |
|---|---|
| `<name>_cleaned.txt` | Same ezCol layout as the input. Interference-hit values are replaced by the local sky model; every other value is copied unchanged, so it works with ezCon, ezPlot, etc. |
| `<name>_rfimask.npz` | `ant_mask`, `ref_mask` (True = RFI), `*_prob` (network probability), `*_bad` (whole-spectrum flags), timestamps |
| `<name>_rfi.png` | before / network probability / after waterfalls for both streams |
| `rfi_summary.csv` | one line per file: spectra, % pixels flagged, bad spectra |

### From Python

```python
from hi_rfi_clean import clean_waterfall, read_ezcol
d = read_ezcol("myscan.txt")
power = d["ant"] ** 2                       # ezCol stores RMS voltage
cleaned, mask, prob, bad = clean_waterfall(power)          # sky_stream=False for a reference stream
```

`clean_waterfall` takes any 2-D array (time × channel) of **linear power**, for any number of
channels and any length (8 spectra or more).

## New in v1.1: hydrogen-line protection and missing spectra

* `--protect auto` (default): for every spectrum the band where Galactic hydrogen can be is worked out from the
  ezCol header (site, dish azimuth / elevation, frequencies → Galactic l, b and the LSR correction, then a flat
  rotation curve ±45 km/s). Inside it only flags above `--strong` sigma (default 7) and whole bad spectra are kept,
  so bright, changing hydrogen is not taken for interference. Example: 4 Jan 2024 antenna stream, 0.18% flagged
  without protection → 183 hydrogen flags released. Also `velocity:v1:v2`, `freq:f1:f2`, `channels:a:b`, `off`;
  `--az-offset` corrects the pointing.
* `--fill-gaps N` estimates spectra missing in time gaps of up to N spectra (linear interpolation per channel,
  flagged values not used); `--extend N` extrapolates N spectra at each end; `--fill-noise` adds realistic noise.
  Longer gaps are reported only. Estimates are written into the ezCol file in time order and listed in
  `<name>_estimated_spectra.json`. Accuracy on LRO-H1 data: about 1.2–1.4× single-spectrum noise.
* The GUI has both on the Clean tab (Hydrogen protection; Estimate missing spectra).

## How it works

1. **Take out gain jumps.** Each spectrum's overall level is measured and followed with a
   5-spectrum running median. Sudden receiver gain steps are divided out, so they aren't
   mistaken for interference; short broadband bursts are too brief to be removed this way.
2. **Remove the sky.** On a drift scan the sky changes slowly: with a 15° beam a source takes
   about an hour to pass. A running median along time (21 spectra ≈ 7–8 minutes) models
   the sky and the receiver gain. Dividing by it leaves noise plus interference. The residual
   is scaled per channel by its robust scatter, giving a "z waterfall".
   The antenna and reference streams are treated separately. Interference in the reference
   (1423.4 MHz) would appear as a *dip* in Ant/Ref, so both must be cleaned.
3. **Detect with the network.** A small U-Net (a convolutional network that looks at
   neighbourhoods of the waterfall at three scales) gives every pixel an RFI probability.
   It sees two views: the time residual, and a frequency residual that keeps steady
   narrow carriers (which a time median hides). It recognises shapes (lines, bursts,
   drifting tracks), not just bright pixels, so it finds weak but extended interference that
   a simple threshold misses.
4. **Flag.** Pixels above the threshold are flagged, plus one channel either side (spectral
   leakage), plus isolated spikes above 7σ (one-pixel events have no shape for the network to
   learn). **Hydrogen is protected:** in the antenna stream, a steady narrow feature is only
   flagged if it persists through more than 80% of the file. Cold hydrogen is narrow too,
   but it changes as the sky drifts past; carriers and receiver spurs do not. Spectra with
   more than 8% of their channels flagged are marked bad as a whole.
5. **Repair.** Each flagged pixel is replaced by interpolating in time between the nearest clean
   values of the same channel. This follows the drifting sky and any gain changes. Carriers
   that last longer than the window are interpolated across frequency instead. The file
   stays complete and every unflagged value is copied unchanged.

### How the network was trained

Real RFI is rare in the LRO-H1 data (0.05% of pixels), too little to learn from. So the
network was trained on real data segments with interference *injected* into the power, which
gives exact labels. It learned on 56 antenna/reference streams; 3 days (6 streams) were held
back for testing. Eight kinds of interference were injected, at strengths from below the noise
to 100× above it:

* steady narrowband carriers (with FFT leakage sidelobes)
* intermittent (on/off) carriers
* drifting carriers
* broadband bursts (whole spectrum, 1–4 samples)
* part-band bursts
* impulsive spikes
* gain dropouts
* very weak persistent carriers (0.6–2.5 σ per pixel)

The pixels that the classical flagger marks as real RFI in the training data were left out of
the loss, so they neither teach nor penalise the network.

## How well it works

Tested on three days of LRO-H1 data the network never saw in training (11 Jan, 5 Jul and
2 Nov 2024), with interference injected at known strengths. The figures are the fraction of
affected pixels found:

| Interference | strength (σ per pixel) | network | classical 6σ flagger |
|---|---|---|---|
| steady carrier | 8 | 69% | 2% |
| intermittent carrier | 15 | 69% | 17% |
| drifting carrier | 5 | 85% | 34% |
| broadband burst | 15 | 53% | 4% |
| part-band burst | 15 | 100% | 64% |
| isolated spikes | 15 | 44% | 47% |
| very weak carrier | 0.6–2.5 | 16% | 0% |
| **false flags on clean data** | – | **0.052%** | 0.048% |

See `rfi_nn_evaluation.png`. On the real LRO-H1 files the tool:

* keeps the file format exactly: same lines, header and values per row;
* changes the hydrogen profiles of clean days by no more than about 1× the noise.

Example output: `example_240607_rfi.png` (7 June 2024, the day with the most interference).

## Retraining

The Train tab is the easy way. From the command line (needs PyTorch):

```
python train_rfi_unet.py --data D:\my\data --steps 4000 --out models\mine.hirfi --name "My model"
python train_rfi_unet.py --init models\mine.hirfi --data D:\new\data --steps 1000 --out models\mine_v2.hirfi
python train_rfi_unet.py --init models\mine_v2.hirfi --marks-only --steps 300 --out models\mine_v3.hirfi
```

The original form `python train_rfi_unet.py DATA_FOLDER 3000` still works. It writes
`rfi_unet_weights.npz` next to the script.
`evaluate_rfi.py` reproduces the test figure `rfi_nn_evaluation.png`.

## Limits

* It assumes the sky varies slowly compared with the 21-spectrum window, which is true for
  drift scans with a wide beam. For tracking observations or fast-changing pointings, use a
  shorter `--window`.
* Interference that is constant in time *and* smooth across the band looks like the sky, and no
  method based on time variation can separate it.
* Slow receiver gain excursions that also change the band shape (as on 7 June 2024) are not RFI
  in the usual sense. The tool flags only their strongest parts. They cancel largely in Ant/Ref.
* Receiver spurs that appear identically in the antenna and reference streams cancel in
  Ant/Ref and are left alone on purpose.
* The network was trained on a 256-channel, ~2.4 MHz band. It works on other channel counts,
  but if your receiver is very different, retrain it on your own data.
