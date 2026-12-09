# Datasets and provenance

Two public corpora are used. Both were recorded at UNSW Canberra, but by **different flow exporters**
(Argus/Bro vs Zeek), which is what makes the cross-corpus question meaningful. Nothing else was used
for the results of the article.

| | UNSW-NB15 | TON_IoT (network) |
|---|---|---|
| Reference | Moustafa & Slay, MilCIS 2015 | Alsaedi et al., IEEE Access 8:165130–165150, 2020, doi:10.1109/ACCESS.2020.3022862 |
| Exporter | Argus + Bro (49 features) | Zeek (connection, DNS, HTTP, SSL fields) |
| Origin | UNSW Canberra Cyber Range, IXIA PerfectStorm traffic generator | UNSW Canberra IoT/IIoT testbed |
| File used | official training/testing partition (`UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv`) | `Train_Test_Network.csv` |
| Mirror downloaded | `https://raw.githubusercontent.com/InitRoot/UNSW_NB15/master/UNSW_NB15.zip` | `https://raw.githubusercontent.com/thawatchai2799/SecurityArchitectureSmartCityIoT/main/data/TON_IoT_Train_Test_Network.csv` |
| SHA-256 | zip `1389c2ff…3ad6`; training CSV `9a2cfb99…4754`; testing CSV `46b708f8…8d71` | `3019999c…405d` |
| Flows | 257,673 (175,341 + 82,332) | 211,043 |
| Attack share | 63.9 % | 76.3 % |
| Records whose feature vector occurs more than once | 46.5 % | 59.1 % |
| Redundant (feature vector, label) copies | 40.2 % | 55.8 % |
| Raw records identical on every column | 40.2 % | 9.7 % |
| Labels | normal / attack (the mirror carries no attack categories) | normal + 9 attack types |

Full hashes are in `scripts/download_public_mirrors.py`, which downloads both files and checks them.
Mirrors were used so that the download can be scripted and pinned by hash; the UNSW-NB15 partition
sizes (175,341 training and 82,332 testing flows) are those of the official partition. Users should follow the terms of use on the
official dataset pages and cite the two papers above.

## Fields excluded
Identifiers (addresses, ports), free-text fields (DNS query, TLS subject/issuer, HTTP URI and user
agent, Zeek `weird_*`), labels, UNSW-NB15 TTL and `ct_*` history counters (no Zeek counterpart).

## Split protocols (leakage audit, Table 2 of the manuscript)
| Corpus | Protocol | Train / val / test | Test copies of training flows | Test hosts seen in training |
|---|---|---|---|---|
| UNSW-NB15 | `official` | 149,039 / 26,302 / 82,332 | 9.8 % | n/a (no host field) |
| UNSW-NB15 | `official_dedup` | 149,039 / 26,302 / 73,791 | 0.0 % | n/a |
| TON_IoT | `random` | 147,729 / 31,657 / 31,657 | 57.8 % | 100 % |
| TON_IoT | `dedup_random` | 65,331 / 13,994 / 13,996 | 0.0 % | 100 % |
| TON_IoT | `host_disjoint` | 168,475 / 6,065 / 36,503 | 69.2 % | 0 % |
| TON_IoT | `dedup_host_disjoint` | 48,049 / 43,586 / 1,682 | 0.0 % | 0 % |

The combined protocol is a stress test: after de-duplication three of 49 source hosts emit 94 % of the attack flows, so its test set holds only 2 attacking hosts.

All pre-processing statistics are fitted on training rows only. These figures are produced by stage A of
`src/rxids/realexp.py` and stored in `results_real/A_split_audit.csv`.

## Corpora of the earlier (rejected) version
CICIDS2017, CSE-CIC-IDS2018 and CICIoT2023 were used in the earlier per-window CNN–LSTM study. They are
**not** used for any result of the present article.
