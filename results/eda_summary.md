# EDA summary (CICIoT2023)

## train
- rows: 5,491,971; features: 46; classes: 34
- NaN cells: 0; inf cells: 0; exact duplicate rows: 1,377,193 (25.1%)
- constant columns: ['Telnet', 'IRC']
- memory: 1364 MB

Most skewed features (train sample): Drate (688), SSH (154), flow_duration (135), ARP (110), DNS (84), Covariance (53), urg_count (24), Rate (22)

## validation
- rows: 1,176,851; features: 46; classes: 34
- NaN cells: 0; inf cells: 0; exact duplicate rows: 132,105 (11.2%)
- constant columns: ['Telnet', 'SMTP', 'IRC']
- memory: 292 MB

## test
- rows: 1,176,851; features: 46; classes: 34
- NaN cells: 0; inf cells: 0; exact duplicate rows: 131,185 (11.1%)
- constant columns: ['Telnet', 'SMTP', 'IRC']
- memory: 292 MB

## Class distribution (train)
- benign rows: 129,538 (2.36%); attack rows: 5,362,433
- largest class: DDoS-ICMP_Flood (848,088); smallest: Uploading_Attack (140)
- imbalance ratio (max/min): 6058

| label                   |   train |   validation |   test |   train_share_% |
|:------------------------|--------:|-------------:|-------:|----------------:|
| DDoS-ICMP_Flood         |  848088 |       182011 | 180447 |          15.442 |
| DDoS-UDP_Flood          |  637558 |       136466 | 136717 |          11.609 |
| DDoS-TCP_Flood          |  528499 |       113888 | 113735 |           9.623 |
| DDoS-PSHACK_Flood       |  481254 |       102985 | 103326 |           8.763 |
| DDoS-SYN_Flood          |  478653 |       102644 | 102208 |           8.716 |
| DDoS-RSTFINFlood        |  475441 |       101563 | 101819 |           8.657 |
| DDoS-SynonymousIP_Flood |  422083 |        90795 |  90480 |           7.685 |
| DoS-UDP_Flood           |  390422 |        83446 |  83627 |           7.109 |
| DoS-TCP_Flood           |  314174 |        67056 |  67697 |           5.721 |
| DoS-SYN_Flood           |  237573 |        51115 |  51116 |           4.326 |
| BenignTraffic           |  129538 |        27519 |  27709 |           2.359 |
| Mirai-greeth_flood      |  116133 |        24910 |  24934 |           2.115 |
| Mirai-udpplain          |  104814 |        22314 |  22536 |           1.908 |
| Mirai-greip_flood       |   88821 |        18867 |  19279 |           1.617 |
| DDoS-ICMP_Fragmentation |   53046 |        11430 |  11402 |           0.966 |
| MITM-ArpSpoofing        |   36316 |         7741 |   7840 |           0.661 |
| DDoS-UDP_Fragmentation  |   34169 |         7221 |   7224 |           0.622 |
| DDoS-ACK_Fragmentation  |   33581 |         7194 |   7292 |           0.611 |
| DNS_Spoofing            |   21214 |         4565 |   4570 |           0.386 |
| Recon-HostDiscovery     |   15737 |         3482 |   3331 |           0.287 |
| Recon-OSScan            |   11587 |         2500 |   2433 |           0.211 |
| Recon-PortScan          |    9648 |         2083 |   2082 |           0.176 |
| DoS-HTTP_Flood          |    8487 |         1833 |   1805 |           0.155 |
| VulnerabilityScan       |    4396 |          905 |    913 |           0.08  |
| DDoS-HTTP_Flood         |    3371 |          706 |    709 |           0.061 |
| DDoS-SlowLoris          |    2757 |          620 |    622 |           0.05  |
| DictionaryBruteForce    |    1541 |          290 |    319 |           0.028 |
| BrowserHijacking        |     665 |          158 |    134 |           0.012 |
| CommandInjection        |     620 |          132 |    119 |           0.011 |
| SqlInjection            |     590 |          148 |    148 |           0.011 |
| XSS                     |     414 |           91 |    103 |           0.008 |
| Backdoor_Malware        |     392 |           93 |     89 |           0.007 |
| Recon-PingSweep         |     249 |           45 |     53 |           0.005 |
| Uploading_Attack        |     140 |           35 |     33 |           0.003 |