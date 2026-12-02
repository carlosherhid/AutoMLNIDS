# Datasets

This repository contains no data. The paper runs the same experiments on three public network-intrusion datasets, which must be downloaded from their
original sources. This file records, for each one, where it comes from, under which terms it is distributed, how to cite it, which files were used (with
SHA-256 checksums), and what the pipeline does with it. The terms were read on the pages listed below on 2026-11-24; those pages are authoritative and this
summary is not legal advice. Items marked *(not on the page)* were not found there.

| Dataset (folder name) | Source | Files used | Rows before de-duplication | Terms stated by the source |
|---|---|---|---|---|
| CICIDS2017, corrected release (`CICIDS2017_improved`) | [CIC-IDS2017](https://www.unb.ca/cic/datasets/ids-2017.html), corrected flows from the [CNS 2022 site](https://intrusion-detection.distrinet-research.be/CNS2022/) | 5 daily CSVs | 2,099,971 (after removing rows with missing or infinite values) | "publicly available for researchers" (original); no licence on the corrected release's pages |
| UNSW-NB15 (`UNSW_NB15`) | [UNSW Canberra](https://research.unsw.edu.au/projects/unsw-nb15-dataset) | training-set and testing-set CSVs | 257,673 | free for academic research; commercial use to be agreed with the authors |
| TON_IoT, network data (`TON_IoT`) | [UNSW Canberra](https://research.unsw.edu.au/projects/toniot-datasets) | `train_test_network.csv` | 211,043 | free for academic research; commercial use after asking the author |
| CICIoT2023 (`CICIoT2023`; supported, **no results included**) | [CIC IoT Dataset 2023](https://www.unb.ca/cic/datasets/iotdataset-2023.html) | none used for the paper | - | no licence on the page *(not on the page)* |

The MIT licence of this repository covers the code only. It does not change the terms above. No trained model weights are distributed: the firmware headers that
hold them (`exp6_*_model.h` in `examples/IoT_test/m5stack_ids_eval/`) are generated from a checkpoint and are not versioned.

## What the pipeline does with every dataset

`examples/CICIDS2017/scripts/dataset_creator.py` builds, for each seed *i* in 0-4, the split `split_<i>`:

1. Reads the raw CSVs (in a fixed file order, see `docs/EXPERIMENTS_LOG.md`), drops the identifier and text columns listed below, and binarizes the label (benign = 0, anything else = 1).
2. Removes rows with missing or infinite values, then exact duplicate rows and every feature vector that appears with both labels, **before** splitting.
3. Draws a class-balanced sample with the seed and splits it 56 % train / 14 % validation / 15 % test / 15 % fine-tune.
4. Fits a Min-Max scaler on the training part only and applies it to the other parts (values outside the training range are clipped to [0, 1]).

Counts (identical for the five seeds unless stated; they are also written to `split_<i>/split_info.json`):

| Dataset | Rows after removing duplicates | Vectors with both labels (removed) | Numeric features kept | Train / validation / test / fine-tune rows |
|---|---|---|---|---|
| `CICIDS2017_improved` | 1,715,197 | 14 | 82 | 316,168 / 79,042 / 84,688 / 84,688 |
| `UNSW_NB15` | 152,825 | 422 | 39 | 75,629 / 18,908 / 20,258 / 20,259 |
| `TON_IoT` | 93,272 | 25 | 14 | 26,392 / 6,599 / 7,069 / 7,070 |

Every part is about half attack and half benign (for example 158,084 attack rows out of 316,168 in the training part of `CICIDS2017_improved`; in `UNSW_NB15` the
training part has 37,814 or 37,815 attack rows depending on the seed).

## CICIDS2017, corrected release (`CICIDS2017_improved`)

* **Original dataset:** Sharafaldin, Habibi Lashkari and Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", 4th International Conference on Information Systems Security and Privacy (ICISSP), 2018. The page asks users of the dataset to cite this paper.
* **Corrected release:** the flows of CIC-IDS2017 regenerated and relabelled after the labelling and feature-extraction errors found in the original. The download is `CICIDS2017_improved.zip` from the CNS 2022 site above (daily CSVs). Cite the work that describes it: Liu, Engelen, Lynar, Essam and Joosen, "Error Prevalence in NIDS datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018", IEEE Conference on Communications and Network Security (CNS), 2022, pp. 254-262, which is the citation given on that site; and Engelen, Rimmer and Joosen, "Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study", IEEE Security and Privacy Workshops (SPW), 2021 *(this citation is not on the CNS 2022 pages; check it before submission)*.
* **Terms:** the original page says that the labelled flows and the CSV files "are publicly available for researchers" and asks for the citation above. The CNS 2022 pages state no licence *(not on the page)*.
* **Label handling:** the corrected release labels some flows `<attack> - Attempted`. The pipeline treats them as benign, as the release's authors recommend (they warn against using them as a separate class). The label column is `Label`; the benign value is `BENIGN`.
* **Excluded columns:** `id`, `Flow ID`, `Src IP`, `Dst IP`, `Src Port`, `Dst Port`, `Timestamp`, `Attempted Category`.
* **Known issue, not corrected:** `Fwd Header Length` and `Bwd Header Length` hold 309 and 472 negative values out of about 2.1 million flows (down to -32,764, consistent with a
  16-bit overflow of the feature extractor; 304 of 309 and 465 of 472 are benign flows). They set the minimum of the Min-Max scaling of those two columns, so the central 98 %
  of the training rows of split 0 fall in 7 and 8 of the 255 input codes of an 8-bit input. The logarithmic Min-Max, which is applied to the Min-Max-scaled values, leaves them in 2
  codes; the quantile transform, which only uses the order of the values, is not affected. The effect on the accuracy has not been measured.
* **Files (SHA-256):**

```
ebd499e6f23bd59f9cb81bec28178491b02b925fa5640a24215c9437d79482d0  CICIDS2017_improved/original/friday.csv
51fe5dc962626efb4ae70dce0303072fb780da0932822b651202ee9c2fbc1aff  CICIDS2017_improved/original/monday.csv
78a4d11eaf473d099e30e71ddb01e0f38218e844c0a9cdd36602145d674af482  CICIDS2017_improved/original/thursday.csv
e2a0a5b631dfc6b455cc9f9a88b944110637d70a7f74171473925f76f38b6b0c  CICIDS2017_improved/original/tuesday.csv
bf46c5f3c792e8817381f724511229569606918eaf07ac986d7a2592b6341bc2  CICIDS2017_improved/original/wednesday.csv
```

## UNSW-NB15 (`UNSW_NB15`)

* **Terms:** "Free use of the UNSW-NB15 dataset for academic research purposes is hereby granted in perpetuity." Use for commercial purposes "should be agreed by the authors". The page does not mention redistribution *(not on the page)*. Last updated 2 June 2021.
* **Citation:** the page asks users to cite five papers:
  1. Moustafa and Slay, "UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set)", Military Communications and Information Systems Conference (MilCIS), IEEE, 2015.
  2. Moustafa and Slay, "The evaluation of Network Anomaly Detection Systems: Statistical analysis of the UNSW-NB15 dataset and the comparison with the KDD99 dataset", Information Security Journal: A Global Perspective, 2016.
  3. Moustafa et al., "Novel geometric area analysis technique for anomaly detection using trapezoidal area estimation on large-scale networks", IEEE Transactions on Big Data, 2017.
  4. Moustafa et al., "Big data analytics for intrusion detection system: statistical decision-making using finite Dirichlet mixture models", in Data Analytics and Decision Support for Cybersecurity, Springer, 2017, pp. 127-156.
  5. Sarhan, Layeghy, Moustafa and Portmann, "NetFlow Datasets for Machine Learning-Based Network Intrusion Detection Systems", BDTA 2020 / WiCON 2020, Springer (arXiv:2011.09144).
* **Files:** the two CSV partitions provided by the authors, concatenated (257,673 rows in total). The label column is `label` (0 = benign, 1 = attack); `attack_cat` holds the attack family and is used only for the per-family analysis.
* **Excluded columns:** `id`, `attack_cat`; text columns `proto`, `service`, `state`.
* **Files (SHA-256):**

```
734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559  UNSW_NB15/original/UNSW_NB15_testing-set.csv
bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa  UNSW_NB15/original/UNSW_NB15_training-set.csv
```

## TON_IoT, network data (`TON_IoT`)

* **Terms:** "Free use of the TON_IoT datasets for academic research purposes is hereby granted in perpetuity." Use for commercial purposes "is allowable after asking the author" of the dataset. The page does not mention redistribution *(not on the page)*. Last updated 2 June 2021.
* **Citation:** the page asks users to cite eight papers:
  1. Moustafa, "A new distributed architecture for evaluating AI-based security systems at the edge: Network TON_IoT datasets", Sustainable Cities and Society, 2021, 102994.
  2. Booij, Chiscop, Meeuwissen, Moustafa and den Hartog, "ToN_IoT: The role of heterogeneity and the need for standardization of features and attack types in IoT network intrusion datasets", IEEE Internet of Things Journal, 2021.
  3. Alsaedi, Moustafa, Tari, Mahmood and Anwar, "TON_IoT telemetry dataset: a new generation dataset of IoT and IIoT for data-driven intrusion detection systems", IEEE Access 8, 2020, pp. 165130-165150.
  4. Moustafa, Keshk, Debie and Janicke, "Federated TON_IoT Windows Datasets for Evaluating AI-Based Security Applications", TrustCom 2020, pp. 848-855.
  5. Moustafa, Ahmed and Ahmed, "Data Analytics-Enabled Intrusion Detection: Evaluations of ToN_IoT Linux Datasets", TrustCom 2020, pp. 727-735.
  6. Moustafa, "New Generations of Internet of Things Datasets for Cybersecurity Applications based Machine Learning: TON_IoT Datasets", eResearch Australasia Conference, 2019.
  7. Moustafa, "A systemic IoT-Fog-Cloud architecture for big-data analytics and cyber security systems: a review of fog computing", arXiv:1906.01055, 2019.
  8. Ashraf, Keshk, Moustafa, Abdel-Basset, Khurshid, Bakhshi and Mostafa, "IoTBoT-IDS: A Novel Statistical Learning-enabled Botnet Detection Framework for Protecting Networks of Smart Cities", Sustainable Cities and Society, 2021, 103041.
* **Files:** `Train_Test_Network` (`train_test_network.csv`), 211,043 rows (50,000 normal and 161,043 attack). Other sources cite a variant of this file with 461,043 rows; the checksum below identifies the one used here. The label column is `label` (0 = normal, 1 = attack); `type` holds the attack family and is used only for the per-family analysis.
* **Excluded columns:** `type`, `ts`, `src_ip`, `src_port`, `dst_ip`, `dst_port`; 24 text columns (`proto`, `service`, `conn_state`, the `dns_*`, `ssl_*`, `http_*` text fields and `weird_*`), which leaves 14 numeric features.
* **Files (SHA-256):**

```
26ddc513552de36de6428b2e578efaed2b57504c716dfba847cc0109a64e1974  TON_IoT/original/train_test_network.csv
```

## CICIoT2023 (`CICIoT2023`)

The scripts can build it (`examples/CICIoT2023/`), but no result of the paper uses it. Cite: Neto, Dadkhah, Ferreira, Zohourian, Lu and Ghorbani, "CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment", Sensors 23(13), 5941, 2023, doi:10.3390/s23135941 (the dataset page itself gives this reference as "submitted to Journal of Sensors"). The page states no licence *(not on the page)*.

## Checking that you have the same files

```bash
cd <data folder>
sha256sum CICIDS2017_improved/original/*.csv UNSW_NB15/original/*.csv TON_IoT/original/*.csv
```

The sums must equal the ones above. Different sums mean a different release of the files (the sources can republish them), and the splits and results will differ.
