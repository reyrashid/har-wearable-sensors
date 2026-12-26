# Results

Data: uci. Test set: 2947 windows from 9 volunteers not used in training. Seed: 42.

| Model | Test accuracy | Macro-F1 | Parameters / features | Training time (s) |
|---|---|---|---|---|
| Random forest (time features) | 0.811 | 0.808 | 54 features | 1 |
| Random forest (time + frequency) | 0.879 | 0.875 | 72 features | 1 |
| 1D CNN | 0.913 | 0.913 | 94,726 params | 9 |
| LSTM | 0.875 | 0.876 | 52,870 params | 35 |

## Per-class F1 (test set)

| Activity | Random forest (time features) | Random forest (time + frequency) | 1D CNN | LSTM |
|---|---|---|---|---|
| WALKING | 0.662 | 0.892 | 0.990 | 0.862 |
| WALKING_UPSTAIRS | 0.697 | 0.846 | 0.917 | 0.845 |
| WALKING_DOWNSTAIRS | 0.818 | 0.829 | 0.936 | 0.975 |
| SITTING | 0.821 | 0.831 | 0.812 | 0.803 |
| STANDING | 0.848 | 0.853 | 0.852 | 0.798 |
| LAYING | 1.000 | 1.000 | 0.974 | 0.974 |
