# Explainability: security interpretation

Method: exact TreeSHAP (XGBoost `pred_contribs`) on a class-balanced sample of 26,061 validation flows (at most 1,000 per fine label), plus XGBoost total-gain and Random Forest impurity importances. The test set was not used. Figures: `results/explain/`. Behavioural readings below are interpretations of SHAP output, not causal tests.

## Binary detector (attack vs benign)
| rank | feature | mean abs SHAP | XGB gain share | RF impurity |
|---|---|---|---|---|
| 1 | IAT | 4.33 | 0.037 | 0.227 |
| 2 | rst_count | 2.95 | 0.912 | 0.352 |
| 3 | urg_count | 0.92 | 0.004 | 0.211 |
| 4 | Max | 0.67 | 0.001 | 0.003 |
| 5 | Variance | 0.66 | 0.007 | 0.020 |

The three importance measures disagree on order but agree that `IAT`, `rst_count` and `urg_count` carry the decision.

- `rst_count` / `urg_count` are TCP RST/URG flag counts per flow window. Flooding tools (RST-FIN, SYN, ACK floods) produce flag distributions that normal device traffic does not, so a flag-count signal is a plausible behavioural indicator [interpretation, not tested].
- `IAT` is the largest SHAP feature, but it is suspicious (see `results/security/iat_ablation.csv`): its values cluster by attack type (about 83 M for floods, about 166 M for several scans/spoofing, about 0 for others) rather than varying like a timing statistic. A model using `IAT` alone detects 98.4% of attacks at 0.54% false alarms. Without `IAT`, the 8-class macro-F1 drops from 0.892 to 0.739. This looks like a capture-setup artefact [inference], so scores on this dataset probably overstate what the models would do on other networks.

## 8-class model (own-class SHAP per family, `IAT` excluded from the heatmap)
- Mirai: `Protocol Type` (3.63) and `Min` (1.91). The Mirai floods include GRE-encapsulated variants, so the protocol field separates them [inference].
- Recon: `Header_Length`, `Variance`, `fin_count`, `syn_count`. Scans send many small probe packets with scan-specific flags.
- Spoofing: `Header_Length`, `rst_count`, `urg_count`. ARP/DNS spoofing frames have small, characteristic headers.
- BruteForce: `SSH` (1.26): the SSH-service indicator separates dictionary attacks on SSH from other traffic.
- Web: `flow_duration` (1.01), `Rate`, `Duration` (which the dataset paper defines as the IP time-to-live, not a time span): flow timing and TTL differ from benign sessions [interpretation].
- DDoS/DoS: dominated by `IAT`, then `Tot size` / `AVG` (DDoS) and `AVG` / `urg_count` (DoS). The DDoS-vs-DoS split depends strongly on `IAT` (DDoS recall 0.9998 -> 0.870 without it).

## Takeaways
1. The detector is accurate largely because a few features separate classes cleanly in this capture; behaviour-based features (flag counts, header length, service flags) support the same decisions for scans, spoofing and brute force.
2. The weak families (Web, BruteForce) have no dominant behavioural feature: SHAP mass is spread thinly, which matches their low recall.
