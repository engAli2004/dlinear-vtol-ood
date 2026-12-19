# DLinear on Out-of-Domain VTOL Telemetry

Capstone project, LEBNET AI Fellowship (Tech Fellows Cohort 4).

Reproduction of **"Are Transformers Effective for Time Series Forecasting?"**
(Zeng et al., AAAI 2023 Oral, arXiv:2205.13504), extended with a new
out-of-domain benchmark built from 50 Hz VTOL aircraft flight telemetry.

Paper code: https://github.com/cure-lab/LTSF-Linear
Simulator that produced the data: https://github.com/engAli2004/vtol-digital-twin

## Headline results

Test MSE at pred_len = 96, as lookback grows:

| Model             | sl=96  | sl=192 | sl=336 | Change  |
|-------------------|--------|--------|--------|---------|
| Linear            | 3.1700 | 3.6170 | 4.1890 | +32.1%  |
| DLinear           | 3.1681 | 3.5624 | 4.1784 | +31.9%  |
| NLinear           | 3.1225 | 3.5691 | 4.1898 | +34.2%  |
| PatchTST          | 3.0510 | 3.4555 | —      | +13.3%* |
| Naive persistence | 2.9915 | 3.0366 | 3.0649 | +2.5%   |

Change = sl=96 → sl=336. \*PatchTST: sl=96 → sl=192 (no sl=336 run). Single run per setting (`--itr 1`), so differences of a few hundredths, such as Linear 3.1700 vs DLinear 3.1681, are within run-to-run noise.

Three findings that differ from the paper:

1. **Longer lookback hurts.** All linear models degrade 32-34% as lookback
   grows from 96 to 336. The zero-parameter control moves 2.5% over the same
   windows, so the effect is in the models, not the test data. The paper uses
   the opposite claim to justify lookbacks of 336 and 720.
2. **A zero-parameter baseline wins at short horizons.** Persistence beats
   DLinear at 1.9 s. Learned models only overtake it past roughly 3 s, and
   at lookback 336 they never do.
3. **Normalization may matter more than linearity (hypothesis).** At
   sl=96, persistence (2.99), PatchTST with RevIN (3.05) and NLinear (3.12)
   score best, and PatchTST, a transformer, degrades least with longer
   lookback (+13% from 96 to 192). NLinear, which also normalizes, does
   not keep its edge at sl=336 (4.19, same as DLinear), and Autoformer and
   Informer score well above all of these (best Autoformer run: 5.71). With
   one run per setting this is a lead to test, not a result.

Also: Autoformer scored 326.61 at lr=5e-4 and 5.7112 at lr=1e-4. The first
run had diverged. Single-learning-rate comparisons can overstate the
linear-model advantage by more than an order of magnitude.

## Contents

    vtol_all.csv       Prepared dataset, 16,544 rows x 15 cols, 50 Hz
    segments.json      Flight segment boundaries and train/test assignment
    dataset_vtol.py    Seam-aware PyTorch Dataset for the LTSF-Linear repo

## Dataset

Fourteen channels logged at 50 Hz from a VTOL (vertical take-off and landing)
aircraft simulator built in ROS 2 Humble and Gazebo Classic 11:
x, y, z, vx, vy, vz, roll, pitch, yaw, four rotor speeds, pusher speed.

| Segment | Split | Rows  | Duration | Character                            |
|---------|-------|-------|----------|--------------------------------------|
| f02     | train | 4,187 | 83.7 s   | Nominal hover, transition, cruise    |
| f04     | train | 4,380 | 87.6 s   | Nominal, reaches x = 144 m           |
| f05a    | test  | 4,513 | 90.3 s   | Climb to z = 35 m, deep stall        |
| f05b    | test  | 3,464 | 69.3 s   | Post-stall quadrotor recovery        |

Validation is the final 15% of each training segment. The scaler is fit on
training rows only. `dataset_vtol.py` enumerates valid window start indices
per segment, so no window crosses a flight boundary or the 0.89 s logging
gap at row 4513 of flight 05.

Against training statistics the test set reaches 34.6 sigma on vertical
velocity and 24.9 sigma on altitude. Predicting the training mean scores
MSE 15.05; on in-domain standardized data that value would be near 1.0.

## Reproducing

1. Clone the paper's code:

       git clone https://github.com/cure-lab/LTSF-Linear
       cd LTSF-Linear

2. Skip `requirements.txt` — it pins `torch==1.9.0`, which no longer
   installs. Use PyTorch 2.x.

3. Patch the NumPy 2.0 incompatibility:

       sed -i 's/np\.Inf/np.inf/g' $(grep -rln "np.Inf" . --include="*.py")

4. Copy `dataset_vtol.py` into `data_provider/`, then in
   `data_provider/data_factory.py` add the import and register the loader:

       from data_provider.dataset_vtol import Dataset_VTOL
       # inside data_dict:  'VTOL': Dataset_VTOL,

5. Place `vtol_all.csv` and `segments.json` in a folder and point
   `--root_path` at it. Example run:

       python -u run_longExp.py --is_training 1 \
         --root_path ./data/ --data_path vtol_all.csv \
         --model_id VTOL_96_96 --model DLinear --data VTOL \
         --features M --target z --seq_len 96 --pred_len 96 \
         --enc_in 14 --des Exp --itr 1 --batch_size 32 \
         --learning_rate 0.005

   Transformers additionally need `--label_len 48 --dec_in 14 --c_out 14`.
   PatchTST uses https://github.com/yuqinie98/PatchTST with the same loader
   and `--revin 1 --patch_len 16 --stride 8 --learning_rate 0.0001`.

## Baselines

**Last-value persistence** repeats the final observed sample across the whole
prediction horizon. **Mean predictor** always outputs the training mean. Both
are evaluated on the identical windows the models see, in the same
standardized space, so their MSE is directly comparable.

## Limitations

- Test data comes from one flight, so this characterizes a single
  out-of-domain regime rather than a distribution of them.
- Transformers received a two-point learning-rate sweep and no further tuning; the linear models used one learning rate (0.005).
- One run per configuration (`--itr 1`), no seeds or confidence intervals.
- Timestamps are synthetic, so no model receives temporal encodings.
- Lookback 720 is infeasible: it leaves zero validation windows.
- The validation split falls in the landing phase of each training flight.

## License
MIT for the dataset files and `dataset_vtol.py` in this repository. See [LICENSE](LICENSE). The LTSF-Linear and PatchTST code keep their own licenses.
