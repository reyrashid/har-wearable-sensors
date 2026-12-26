# Human Activity Recognition from Wearable Sensors

A small PyTorch project that classifies human activities from accelerometer and gyroscope time series, and compares deep sequence models with a classical baseline.

I built it to practise the full loop on sensor data: windowed time series, a leakage-free split, a baseline, two neural architectures (1D CNN and LSTM), and an honest evaluation per class.

## Data

[UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones): 30 volunteers wore a smartphone on the waist and performed six activities (walking, walking upstairs, walking downstairs, sitting, standing, laying).

- 9 channels: body acceleration (x, y, z), body gyroscope (x, y, z) and total acceleration (x, y, z)
- Sampled at 50 Hz, cut into windows of 128 samples (2.56 s)
- The dataset authors already provide a split by volunteer (21 train, 9 test), so no person appears in both. This project keeps that split.
- The authors pre-processed the signals (noise filtering, and gravity separated from body acceleration). This project does not add its own filtering.

Reference: Anguita et al., *A Public Domain Dataset for Human Activity Recognition Using Smartphones*, ESANN 2013.

## Approach

| Step | What is done |
|---|---|
| Split | Official train/test split by volunteer. A further 20% of the training **volunteers** is held out for validation, so validation also has no person in common with training. |
| Preprocessing | Per-channel standardisation, with mean and std computed on the training windows only. |
| Baseline | Random forest on hand-crafted features: (a) time-domain only (mean, std, min, max, median, energy per channel), (b) time plus frequency-domain (dominant frequency and spectral energy per channel, from an FFT). |
| 1D CNN | Three convolution blocks with batch norm and max pooling, then global average pooling and a linear layer. |
| LSTM | Two-layer LSTM; the last hidden state is classified. |
| Training | Adam, cross-entropy, early stopping on validation accuracy, best weights restored. Fixed seed. |
| Evaluation | Test accuracy, macro-F1, per-class F1 and a confusion matrix for every model. |

All models are trained on the same training volunteers and evaluated on the same test volunteers, so the comparison is fair.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_all.py                  # downloads the dataset on first use, trains all four models
pytest                             # unit tests (use generated fake data, no download needed)
```

Single model:

```bash
python -m har_sensors.train --model cnn           # or: lstm, rf_time, rf_time_freq
python -m har_sensors.train --model cnn --epochs 40 --seed 1
```

Download the dataset, unzip it (including any zip inside the zip), and run `python run_all.py --data-dir path/to/folder_with_train_and_test`.

`--synthetic` runs the whole pipeline on generated fake data. It is only a smoke test for the code. It writes to `results_synthetic/` (git-ignored), and those numbers must never be reported.

## Results

Test set: 2,947 windows from 9 volunteers not used in training. Single run, seed 42. Reproduce with `python run_all.py`; full output is in [`results/summary.md`](results/summary.md).

| Model | Test accuracy | Macro-F1 | Parameters / features | Training time (s) |
|---|---|---|---|---|
| Random forest (time features) | 0.811 | 0.808 | 54 features | 1 |
| Random forest (time + frequency) | 0.879 | 0.875 | 72 features | 1 |
| 1D CNN | 0.913 | 0.913 | 94,726 params | 9 |
| LSTM | 0.875 | 0.876 | 52,870 params | 35 |

![Model comparison](results/comparison.png)

### Per-class F1 (test set)

| Activity | RF (time) | RF (time + frequency) | 1D CNN | LSTM |
|---|---|---|---|---|
| WALKING | 0.662 | 0.892 | 0.990 | 0.862 |
| WALKING_UPSTAIRS | 0.697 | 0.846 | 0.917 | 0.845 |
| WALKING_DOWNSTAIRS | 0.818 | 0.829 | 0.936 | 0.975 |
| SITTING | 0.821 | 0.831 | 0.812 | 0.803 |
| STANDING | 0.848 | 0.853 | 0.852 | 0.798 |
| LAYING | 1.000 | 1.000 | 0.974 | 0.974 |

### Observations

- **Frequency features matter.** Adding dominant frequency and spectral energy raised the random forest from 81.1% to 87.9% accuracy, with the largest gain on WALKING (F1 0.662 to 0.892).
- **The 1D CNN is the best model** (91.3% accuracy) and trains in 9 seconds. The LSTM (87.5%) is about as accurate as the random forest with frequency features, but takes 35 seconds to train, so on this dataset it adds little over the hand-crafted baseline.
- **Static postures are the hardest.** SITTING and STANDING stay around 0.80 to 0.85 F1 for every model, while the models do much better on the dynamic activities.
- **Caveat:** these are single-seed results. Differences of one or two percentage points (for example LSTM vs. random forest with frequency features) may be within run-to-run noise.

## Project structure

```
har_sensors/data.py       dataset download and loading, windows, standardisation, subject-wise split
har_sensors/features.py   time- and frequency-domain features for the baseline
har_sensors/models.py     1D CNN and LSTM
har_sensors/train.py      training, early stopping, evaluation, plots
run_all.py                runs all models and writes the comparison
tests/test_har.py         unit tests
```
