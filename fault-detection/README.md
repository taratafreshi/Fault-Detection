# Fault Detection with a 1-D CNN (APS360 project)

A 1-D CNN that looks at one cycle (16.7 ms) of the three phase voltages and currents measured at the
start of a 27.6 kV distribution feeder and classifies it as normal operation or one of ten fault types
(AG, BG, CG, AB, BC, CA, ABG, BCG, CAG, ABC). It is compared with a rule-based relay baseline
(phase overcurrent + residual-current ground check), with a focus on high-resistance faults.

## Repository layout

| Path | What it is |
|---|---|
| `matlab/build_feeder.m` | Builds the Simulink feeder model (`fault_model.slx`) and runs a test fault |
| `matlab/fault_data_gen.m` | Runs the simulations and saves one `.mat` file per class in `data/` |
| `data/` | Simulated data: `train_*.mat` (3,300 runs) and `newfeeder_*.mat` (550 runs, test only) |
| `notebooks/fault_detection.ipynb` | Colab notebook: data processing, baseline, CNN, evaluation |
| `python/fault_detection.py` | The same pipeline as a script |
| `python/make_report_numbers.py` | Writes the numbers in `results.json` into the report as LaTeX macros |
| `python/make_model_diagram.py` | Draws the model diagrams |
| `results.json`, `figures/` | Results and figures from the training run |
| `fault_cnn.pt` | Trained CNN weights |
| `report/` | LaTeX source of the progress report |

## Reproduce

1. **Data (MATLAB R2024b + Simscape Electrical):** in `matlab/`, run `build_feeder`, then `fault_data_gen`
   with `TEST_MODE = false` for `SCENARIO = 'train'` and `'newfeeder'`.
2. **Training and evaluation:** open `notebooks/fault_detection.ipynb` in Colab (GPU runtime) with the
   `data/` folder in Google Drive, or run `python python/fault_detection.py --dir . --epochs 15`.

## Results (test set, 30 dB noise)

| | 1-D CNN | Relay baseline |
|---|---|---|
| Accuracy | 99.9% | 91.5% |
| Faults above 250 Ω identified | 99.4% | 18.6% |
| Never-seen 30 km feeder | 98.7% | 83.7% |
