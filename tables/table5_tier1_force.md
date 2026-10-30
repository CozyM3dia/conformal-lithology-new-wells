| scheme   | rule                   |   folds |   tier-1 samples |   miss rate |   review fraction |
|:---------|:-----------------------|--------:|-----------------:|------------:|------------------:|
| block    | fixed_tau=0.01         |      20 |            83105 |       0.336 |             0.014 |
| block    | fixed_tau=0.005        |      20 |            83105 |       0.187 |             0.022 |
| block    | pooledcal_delta=0.1    |      20 |            83105 |       0.38  |             0.05  |
| block    | epen_rho0.3            |      20 |            83105 |       0.098 |             0.346 |
| block    | epen_rho0.3 OR s>=0.01 |      20 |            83105 |       0.02  |             0.347 |
| block    | random_review=0.3      |      20 |            83105 |       0.696 |             0.3   |
| randwell | fixed_tau=0.01         |      28 |            83105 |       0.459 |             0.015 |
| randwell | fixed_tau=0.005        |      28 |            83105 |       0.284 |             0.049 |
| randwell | pooledcal_delta=0.1    |      28 |            83105 |       0.286 |             0.083 |
| randwell | epen_rho0.3            |      28 |            83105 |       0.074 |             0.359 |
| randwell | epen_rho0.3 OR s>=0.01 |      28 |            83105 |       0.037 |             0.36  |
| randwell | random_review=0.3      |      28 |            83105 |       0.7   |             0.3   |