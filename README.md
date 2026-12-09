# Fault Detection with a 1-D CNN (APS360 project)

A 1-D CNN that looks at one cycle (16.7 ms) of the three phase voltages and currents measured at the
start of a 27.6 kV distribution feeder and classifies it as normal operation or one of ten fault types
(AG, BG, CG, AB, BC, CA, ABG, BCG, CAG, ABC). It is compared with a rule-based relay baseline
(phase overcurrent + residual-current ground check) and an MLP, with a focus on high-impedance faults,
and tested on two sets it never saw: a different feeder and arcing high-impedance faults.

## Repository layout

| Path | What it is |
|---|---|
| `matlab/build_feeder.m` | Builds the Simulink feeder model (`fault_model.slx`) and runs a test fault |
| `matlab/fault_data_gen.m` | Runs the resistive-fault simulations and saves one `.mat` file per class in `data/` |
| `matlab/arc_data_gen.m` | Arcing-fault test set: adds a two-diode arc model to the feeder and saves `data/arc_*.mat` |
| `data/` | Simulated data: `train_*.mat` (3,300 runs), `newfeeder_*.mat` (550 runs) and `arc_*.mat` (300 runs) |
| `notebooks/fault_detection.ipynb` | Colab notebook: data processing, relay baseline, CNN, MLP, evaluation (section 7b: relay re-set for the 30 km feeder) |
| `python/fault_detection.py` | The same pipeline as a script |
| `python/make_report_numbers.py` | Writes the numbers in `results.json` into the report as LaTeX macros |
| `python/make_model_diagram.py` | Draws the model diagrams |
| `results.json`, `figures/` | Results and figures from the final run |
| `report/` | LaTeX source of the progress and final reports |

## Data and trained models

The simulated data (`data/*.mat`), the trained models (`fault_cnn.pt`, `fault_mlp.pt`) and all figures are in the
[project's Google Drive folder](https://drive.google.com/drive/folders/1KfynqaP8o46qgtqe6R9OXH5kSMSH3SqF?usp=sharing)
(too large for this repository). They can also be regenerated with the MATLAB scripts below.

## Reproduce

1. **Data (MATLAB R2024b + Simscape Electrical):** in `matlab/`, run `build_feeder`, then `fault_data_gen`
   with `TEST_MODE = false` for `SCENARIO = 'train'` and `'newfeeder'`, then `arc_data_gen` with
   `TEST_MODE = false`.
2. **Training and evaluation:** open `notebooks/fault_detection.ipynb` in Colab (GPU runtime) with the
   `data/` folder in Google Drive, or run `python python/fault_detection.py --dir . --epochs 15`.

## Results (30 dB noise)

| | 1-D CNN | MLP | Relay baseline |
|---|---|---|---|
| Test accuracy (20 km feeder) | 99.9% | 98.6% | 91.4% |
| Faults above 250 Ω identified | 99.4% | 89.7% | 18.6% |
| Never-seen 30 km feeder | 98.7% | 97.5% | 83.5% |
| Arcing faults detected | 71.9% | 59.7% | 21.7% |

The CNN detects every arcing fault at least as strong as the weakest training fault (28 A) but only
51% of weaker ones, so its limit is the range of fault currents it was trained on.
