# Preprocessing report

## 1. Value cleaning
- rows containing NaN/inf removed (EDA found 0): train=5,491,971, validation=1,176,851, test=1,176,851

## 2. Deduplication (exact duplicates, then train/val/test leakage)
| split | raw | after in-split dedup | removed as seen in train | final |
|---|---|---|---|---|
| train | 5,491,971 | 4,114,778 | - | 4,114,778 |
| validation | 1,176,851 | 1,044,746 | 303881 | 740,865 |
| test | 1,176,851 | 1,045,666 | 303655 | 742,011 |
- leakage check passed: no val/test feature vector occurs in train

## 3. Label mapping (34 fine labels -> 8 families; binary attack=1)
| family     |   train |   validation |   test |
|:-----------|--------:|-------------:|-------:|
| DDoS       | 2766731 |       475871 | 475336 |
| DoS        |  843049 |       163693 | 164497 |
| Mirai      |  277687 |        54198 |  54959 |
| Recon      |   40566 |         8501 |   8355 |
| Spoofing   |   56095 |        11659 |  11744 |
| Web        |    2768 |          624 |    594 |
| BruteForce |    1488 |          275 |    300 |
| Benign     |  126394 |        26044 |  26226 |
- train attack share: 96.93%
- validation attack share: 96.48%
- test attack share: 96.47%

## 4. Feature selection (fitted on train)
- constant columns dropped: ['Telnet', 'IRC']
- highly correlated (|r|>0.95) dropped -> kept partner: {'Srate': 'Rate', 'rst_flag_number': 'fin_flag_number', 'cwr_flag_number': 'ece_flag_number', 'ack_count': 'fin_flag_number', 'LLC': 'IPv', 'Std': 'Max', 'Number': 'IAT', 'Magnitue': 'AVG', 'Radius': 'Max', 'Weight': 'IAT'}
- features kept: 34
- log1p applied for the linear model on skewed non-negative columns: ['flow_duration', 'Header_Length', 'Duration', 'Rate', 'Drate', 'ece_flag_number', 'fin_count', 'urg_count', 'rst_count', 'DNS', 'SSH', 'DHCP', 'ARP', 'Tot sum', 'Max', 'Covariance']
- StandardScaler fitted on train only (applied for logistic regression only; trees need no scaling)

## 5. Tuning subsample (stratified by fine label, min 500/class)
- 502,906 rows; attack share 96.95%

## 6. Imbalance strategies (binary, validation set; resampling fitted on the subsample only)
| strategy                                       |   train_rows |   PR-AUC(attack) |   PR-AUC(benign) |   macro-F1 |   benign recall |   attack recall |
|:-----------------------------------------------|-------------:|-----------------:|-----------------:|-----------:|----------------:|----------------:|
| none                                           |       502906 |                1 |           0.9809 |     0.9624 |          0.9308 |          0.9972 |
| class_weight=balanced                          |       502906 |                1 |           0.9803 |     0.9521 |          0.991  |          0.993  |
| random undersampling (attack:benign=0.5 ratio) |        46077 |                1 |           0.98   |     0.9452 |          0.9954 |          0.9916 |
| SMOTE (benign to 30% of attacks)               |       633811 |                1 |           0.9812 |     0.9629 |          0.9477 |          0.9966 |