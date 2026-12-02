# Experiment log

Commands behind the results of the paper, the same for every dataset (`CICIDS2017_improved`, `UNSW_NB15`, `TON_IoT`; the
commands also apply to `CICIoT2023`): data splits, AutoML search, feature selection, the experiments of Table 1 and their repetitions, and the
analyses. On a SLURM cluster the whole sequence after the AutoML search is submitted by
[`cluster/submit_experiments.sh`](../../../cluster/submit_experiments.sh) (see [`../../../cluster/README.md`](../../../cluster/README.md));
this file lists what it runs.

The experiments are defined once, in [`scripts/utils/experiments.py`](../scripts/utils/experiments.py), and selected with
`run_multiseed.py --experiment N`:

| N | Experiment | Flags of `autogluon_to_pytorch_qat.py` |
|---|---|---|
| 1 | Exp. 1: baseline, no early stopping, no LR scheduling | `--normal --qat --disable_early_stopping --disable_lr_scheduler` |
| 2 | Exp. 2: early stopping enabled | `--normal --qat --disable_lr_scheduler` |
| 3 | Exp. 3: LR scheduling enabled | `--normal --qat --disable_early_stopping` |
| 4 | Exp. 4: near-zero rescaling (x1e6) | Exp. 3 + `--scale_close_to_zero` |
| 5 | Exp. 5: Exp. 4 + feature selection | Exp. 4 + `--prune_features --important_features_file <file>` |
| 6 | standardization instead of the rescaling | Exp. 3 + `--preprocess standard` |
| 7 | logarithmic Min-Max instead of the rescaling | Exp. 3 + `--preprocess logminmax` |
| 8 | quantile transform instead of the rescaling | Exp. 3 + `--preprocess quantile` |

Experiments 9-12 are not part of the default sequence (`--experiments "9 10 11 12"`): 9 and 10 repeat Exp. 3 and Exp. 4 with `--qconfig x86` (the
QAT configuration with `reduce_range`), and 11 and 12 repeat them with `--keep_batchnorm` (the BatchNorm layers of the AutoGluon network are kept
while training the FP32 network, folded into the Linear that follows each of them, and the QAT starts from the folded weights; the saved
checkpoints have the same layers as those of the other experiments).

**Quantized engine and QAT configuration.** The QAT configuration is `qnnpack` (unsigned 8-bit activations, symmetric per-tensor int8 weights: one
requantization multiplier per layer, as the firmware implements), and every INT8 number is obtained with an explicitly pinned engine,
`--engine onednn` by default in `autogluon_to_pytorch_qat.py`, `post_training_quantization.py`, `evaluate_checkpoint_metrics.py`,
`build_tradeoff_table.py` and `robustness_noise_eval.py` (PyTorch would otherwise use `x86`, whose kernels saturate on CPUs without VNNI).
The training log also prints the accuracy of the fake-quantized model and of the `x86` engine as diagnostics. The data copies that `--scale_close_to_zero`
or `--prune_features` produce are no longer written next to the dataset (parallel runs overwrote each other's files); `--save_processed_csv` writes them
into the run's `--output_dir`.

**Conversion diagnostics (optional, off by default).** `autogluon_to_pytorch_qat.py --diagnose_conversion` (needs `--qat`) compares the INT8 model with the
fake-quantized one on the test rows, stage by stage, after every reported number and without changing any of them: the error of each stage in quantization
steps (cumulative, and local, with each INT8 stage fed the input of the fake-quantized model), the quantization parameters, the weights of every Linear (share at
code 0 and saturated, requantization multiplier, bias against int32, distance to the fake-quantized weights, ratio of the two weight scales) and the class margins
of the logits; it writes `conversion_diagnostic_exp<N>.csv` into `--output_dir`. `--consistent_weight_quantizer` (needs `--qat`) trains the QAT model with a plain
`FakeQuantize` for the weights, whose scale comes from the observer as in `convert()`, and freezes the observers before `convert()`. The default fused weight
quantizer of PyTorch 2.1 derives a symmetric int8 scale as max(max/127, |min|/128) while `convert()` uses max(|min|, max)/127.5 (measured on the CPU with PyTorch
2.1, and on a GPU node of the cluster with PyTorch 2.4.1: in every Linear layer of the runs checked, the ratio of the fake-quantized scale to the INT8 one was
0.99609-0.99610 or 1.00391-1.00394). The option changes the QAT numerics, so give it its own `--output_dir`; without it every number is that of
the original protocol. In checks made before the validation fix of Section 4 and not repeated since, with Experiment 7 of CICIDS2017 (BatchNorm folded, seeds 0
and 3) the INT8 accuracy went from 94.07 % and 55.63 % to 99.62 % and 99.64 %, equal to the fake-quantized accuracy, and the local error of the first Linear from 6.3
and 7.2 quantization steps to 0.000; with Experiment 6 of TON_IoT and Experiment 4 of UNSW-NB15 (five seeds each) the gap between the fake-quantized and the INT8
accuracy went to 0.00 points while the INT8 accuracy did not change beyond the seed-to-seed noise. `quantization_ablation.py` (evaluation only; written and unit-tested on synthetic data, **not yet run on real results**) measures, on
the FP32 checkpoint of each run, the accuracy with only the input rounded to the uint8 grid of its QAT model, only the weights rounded to the int8 grid, both, and the
real post-training INT8 model.

Seed *S* of experiment *N* is run number `100000 + N*100 + S`: `normal_pytorch_model_exp<run>.pth`,
`qat_pytorch_model_exp<run>.pth` and `execution_log_exp<run>.txt` in `compressed_models/`, and `multiseed_exp<N>_results.csv`
with the five seeds. Seed *S* is trained and tested on its own data split, `split_<S>`.

All commands are run from `examples/CICIDS2017/`. `<data>` is the folder of one dataset, with the raw CSVs in
`<data>/original/` (the dataset is recognized from the name of that folder).

## 1. Data splits

```bash
python scripts/dataset_creator.py --directory <data>/original --seeds 0,1,2,3,4 --cpus 8 --keep-attack-type \
  --file-order "<files in the order of the table below>"   # UNSW_NB15 and CICIDS2017_improved; omit it for TON_IoT (one file)
```

Writes `<data>/balanced_binary/split_<seed>/{train,validation,test,finetune}.csv` for each seed (and
`split_info.json` with the sizes, the dropped columns and the deduplication counts). Exact duplicates, and feature vectors
that appear with both labels, are removed before splitting; each seed draws its own balanced sample and its own split, and the
Min-Max scaling is fitted on the training part only.

The raw files are read in alphabetical order, and `split_info.json` records that order under `files_in_reading_order`. The order decides the
row order and, with it, the splits that a seed produces, so a dataset made of several files gives different splits if they are read in another
order. `--file-order "<file1.csv>,<file2.csv>"` reads them in an explicit order: giving the `files_in_reading_order` of an earlier run reproduces its
splits exactly. The orders of the runs reported here (the order in which the cluster listed the files of each dataset):

| dataset | `--file-order` |
|---|---|
| `UNSW_NB15` | `UNSW_NB15_training-set.csv,UNSW_NB15_testing-set.csv` (reproduces the cluster's `split_0` exactly: checked) |
| `CICIDS2017_improved` | `thursday.csv,wednesday.csv,tuesday.csv,monday.csv,friday.csv` (recorded from the cluster's directory listing; not checked outside the cluster) |
| `TON_IoT` | a single file: the order does not matter |

Two options change how the data is cleaned and are used for sensitivity analyses:

* `--conflicts drop|majority`: feature vectors that appear with both labels are removed entirely (`drop`, default) or kept once with their majority label (`majority`; exact ties are removed).
* `--onehot proto,conn_state,service`: text columns coded as 0/1 indicator columns (the 20 most frequent values of each, the rest as `other`) instead of being dropped.
* `--exclude-attack "DoS Hulk"`: removes every row of the named attack families (comma-separated, matched case-insensitively on the attack-type column; a trailing `*` matches a prefix) before deduplicating and balancing.
* `--drop-columns "sttl,ct_state_ttl"`: removes the named columns on top of the ones the dataset always excludes (raises an error if one does not exist), e.g. for the UNSW-NB15 variant without the TTL variables.
* `--official-split`: for datasets released with an official training file and an official testing file (file names containing `train` and `test`, e.g. UNSW-NB15): duplicates are removed inside each file, the official test set
  becomes the test split (not balanced; `split_info.json` records the share of its rows with an identical twin in train) and the validation and fine-tuning splits are taken from the training set.

For CICIoT2023 pass `--max-rows-per-file 20000`, the per-file cap of the attack files with which its published balanced file was built.

## 2. AutoML baseline (AutoGluon)

```bash
python scripts/automl_model_search.py search --directory <data>/balanced_binary/split_0 --cpus 12 --gpus 1 --attempts 1000 --epochs 1000 --patience 20 --time-limit 40000 --metric accuracy
```

The predictor is trained on `split_0` (`split_0/automl_search`); the other seeds reuse its architecture, and the accuracy of
the AutoGluon model itself is evaluated only on `split_0`.

**Limitation: one architecture search, overlapping splits.** The five splits of a dataset are re-partitions of the same deduplicated pool, so the test rows of
splits 1-4 are not new data for the architecture, which was fitted on the training rows of `split_0` and tuned on its validation rows (the test rows are only
read afterwards, to report accuracies). Share of the test rows of splits 1-4 that were training or validation rows of `split_0`: 62 % in UNSW_NB15 (on the
splits of the cluster), 47 % in TON_IoT (on a local re-creation of its single file) and about 42 % in CICIDS2017_improved (computed from the sizes of the pool
and the sampling procedure, not measured). Two test sets share about 13 % (UNSW_NB15) and 10 % (TON_IoT) of their rows, and 50 % and 37 % of the test rows of a
split are training rows of another split. These overlaps were measured with a one-off script that is not part of this repository. Only the architecture is
reused: every seed trains its own weights from scratch on its own split, and the test rows of a split are disjoint from its own training and validation rows by
construction (the tests check it on synthetic data).

What the results show about its effect: the gap between the validation and the test accuracy of the FP32 model of seed 0 (the split of the search) minus the mean
of the other four seeds, in the seven experiments of the main protocol (`compressed_models_consistent_frozenval`), is +0.29 pp in UNSW_NB15 (+0.17 to +0.45 pp,
positive in all seven; the standard deviation of that gap among the other seeds is about 0.25 pp), -0.12 pp in TON_IoT (-0.44 to +0.27 pp) and +0.006 pp in
CICIDS2017_improved (-0.015 to +0.018 pp). The seven experiments reuse the same splits, so their values are not independent. As the same splits and the same
architecture serve every experiment of a dataset, the effect is expected to be alike in all of them and to cancel in the comparisons between experiments and in
the FP32 - INT8 cost; the absolute accuracies of splits 1-4 are those of an architecture chosen with part of their test rows in sight. Not done: a search on a
split disjoint from the five test sets, one search per split, and an evaluation of the five seeds restricted to the test rows that `split_0` never used for
training or validation.

AutoGluon receives the same Min-Max-scaled files as the replica, but its neural network (`NN_TORCH`) applies its own preprocessing before the first layer: a StandardScaler on the continuous features and a QuantileTransformer on those whose absolute skewness exceeds `proc.skew_threshold` (set to 100 in `automl_model_search.py`). This was read in the source of AutoGluon 0.8.2; the 1.6.2 of the cluster has not been checked. The replica of Experiments 1-3 sees only the Min-Max values, so the two do not see the same input, and a lower accuracy of the replica cannot be attributed to the architecture alone. The replica with AutoGluon's preprocessing has not been tried.

## 3. Feature selection (input of Experiment 5)

```bash
python scripts/feature_ranking.py --dataset-directory <data>/balanced_binary/split_0 --predictor-directory <data>/balanced_binary/split_0/automl_search --algorithm custom_sbe --cpus 6 --time-limit 40000 --metric accuracy --recursive
python scripts/select_features.py --ranking_dir <data>/balanced_binary/split_0/automl_search/feature_ranking_custom_sbe --tolerance 1.0
```

The ranking removes one feature at a time (sequential backward elimination) and records the accuracy on the fine-tuning
split. `select_features.py` keeps the smallest subset whose accuracy is within `--tolerance` percentage points of the accuracy
with all the features, the same rule for every dataset, and writes `important_features.txt` and `feature_selection.json`.

## 4. Experiments 1-8 over 5 seeds

```bash
export OMP_NUM_THREADS=6      # QAT results depend on the number of PyTorch threads; every log records it
for N in 1 2 3 4 6 7 8; do
  python scripts/run_multiseed.py --experiment $N --predictor_path <data>/balanced_binary/split_0/automl_search --data_dir_template "<data>/balanced_binary/split_{seed}" --output_dir <data>/balanced_binary/compressed_models --epochs 100 --batch_size 256 --seeds 0 1 2 3 4
done
python scripts/run_multiseed.py --experiment 5 --important_features_file <data>/balanced_binary/split_0/automl_search/feature_ranking_custom_sbe/important_features.txt --predictor_path <data>/balanced_binary/split_0/automl_search --data_dir_template "<data>/balanced_binary/split_{seed}" --output_dir <data>/balanced_binary/compressed_models --epochs 100 --batch_size 256 --seeds 0 1 2 3 4
```

**Main protocol of the paper (the three datasets; Experiments 1, 2, 3, 4, 6, 7 and 8).** The FP32 network is trained first with its BatchNorm layers (folded into the
next `Linear` when the network has them), the QAT starts from those folded weights, and the weight fake-quantizer rounds on the grid `convert()` uses. The runs go to
their own folder (the name must contain `consistent`; `run_multiseed.py` and `submit_experiments.sh` refuse any other):

```bash
export OMP_NUM_THREADS=6
for N in 1 2 3 4 6 7 8; do
  python scripts/run_multiseed.py --experiment $N --keep_batchnorm --consistent_weight_quantizer --diagnose_conversion --predictor_path <data>/balanced_binary/split_0/automl_search --data_dir_template "<data>/balanced_binary/split_{seed}" --output_dir <data>/balanced_binary/compressed_models_consistent --epochs 100 --batch_size 256 --seeds 0 1 2 3 4
done
# on the SLURM cluster, per dataset (the same seven experiments):
bash code/cluster/submit_experiments.sh <DATASET> --keep-batchnorm --consistent-weight-quantizer --diagnose-conversion --run-name consistent --experiments "1 2 3 4 6 7 8"
```

`--diagnose_conversion` only adds the layer-by-layer comparison of the INT8 and the fake-quantized model; no reported number depends on it. The commands above without
`--keep_batchnorm` and `--consistent_weight_quantizer` (folder `compressed_models`) are the original protocol (BatchNorm-free replica, QAT from random weights, the
default weight quantizer of PyTorch), kept for `CICIDS2017_improved` and `TON_IoT`; with `--keep_batchnorm` only, they are the same protocol as the main one with the default
weight quantizer, the arm of the sensitivity analysis of the quantizer (`compressed_models_bnfold` by default; `compressed_models_qatfp32` with `--run-name qatfp32`, as
used for `CICIDS2017_improved` and `TON_IoT`).

**Validation during the QAT.** The observers of the QAT model are disabled while the validation split is scored and restored afterwards (`frozen_observers` in
[`scripts/utils/quantization.py`](../scripts/utils/quantization.py)), so that they update only on the training batches; a log of a run with this behaviour says
`Validation with the observers frozen`. Before this fix the validation batches updated the observers too (they keep updating in `eval()` mode): this changed the
quantization ranges the next epoch started from and the ones saved with the checkpoint, so it affected the training itself, not only the choice of the epoch. The
results of the main protocol come from runs with the fix (to keep them apart from the earlier ones they were written with `--run-name consistent_frozenval`, folder
`compressed_models_consistent_frozenval`). The other arms (original protocol, sensitivity analysis of the weight quantizer) were run before it and have not been
repeated, so they are not compared with the main protocol. The training script and `run_multiseed.py` refuse to write into a folder that already holds the logs or
checkpoints of the same run.

**Design limitations of the quantization-aware fine-tuning** (kept as they are, none of them tuned):

* It uses the same optimizer and initial learning rate as the FP32 training (Adam, 1e-3); no smaller fine-tuning rate was tried.
* Linear and activation layers are not fused: each linear output is quantized before the activation.
* The observers stay enabled during the whole quantization-aware training; they are frozen only while validating, testing and converting.

**Input-quantization variants (Experiments 13-15).** They use the settings of Experiment 3 and the main protocol, so the same command and the same kind of folder (its name
must contain `consistent`) apply:

```bash
bash code/cluster/submit_experiments.sh <DATASET> --keep-batchnorm --consistent-weight-quantizer --diagnose-conversion --run-name consistent_variants --experiments "13 14 15"
```

Experiment 13 changes the input (`--preprocess pclip99`: the 99th percentile of each feature is taken from the training split only; a feature whose percentile is 0 is left as it
is). Experiments 14 and 15 change only how the network is quantized, so their FP32 network is that of Experiment 3 of the same seed and the two logs must agree on it.
`--float_first_layer` keeps the first `Linear`, and the layers up to the next one, in float32: the input is not quantized, `--diagnose_conversion` is skipped, and the INT8
exporters of the firmware refuse the checkpoint. `--activation_observer histogram` replaces the moving-average min/max observers of the activations, the input included, by a
`HistogramObserver`; it is five to six times slower per training step on a CPU (qnnpack configuration only).

A single run (one seed, one split) is `scripts/autogluon_to_pytorch_qat.py` with the flags of the table, `--data_dir
<data>/balanced_binary/split_<S>`, `--seed <S>` and `--experiment_number <run>`.

## 5. Baselines and analyses

```bash
for S in 0 1 2 3 4; do
  python scripts/baselines_classical_ml.py --data_dir <data>/balanced_binary/split_$S --output_dir <data>/balanced_binary/baselines/split_$S
done
python scripts/run_analyses.py --data_root <data>/balanced_binary --seeds 0 1 2 3 4 --stages ptq equivalence noise resolution tradeoff engines
python scripts/run_analyses.py --data_root <data>/balanced_binary --stages sweep
```

`run_analyses.py` runs, with the arguments that tie each analysis to the runs above, and writes under
`<data>/balanced_binary/analyses/`:

| stage | analysis | script |
|---|---|---|
| `ptq` | static post-training quantization of the FP32 model of each seed, for the experiments of `--ptq_experiments` (default Experiment 1; `--ptq_experiments 3 4 6 7 8` quantizes each one with the input transformation it was trained with) | `post_training_quantization.py` |
| `equivalence` | prediction agreement between the AutoGluon model and the FP32 replica of Experiment 3 (the replica receives the Min-Max data; AutoGluon's network applies its own preprocessing on top of it, see Section 2), seed 0 | `verify_functional_equivalence.py` |
| `noise` | Experiment 4, seed 0, under Gaussian input noise; `--noise_seeds 0 1 2 3 4` runs it for each seed on its own split, in `noise/seed_<s>/` | `robustness_noise_eval.py` |
| `resolution` | resolution that survives 8-bit input quantization, per input representation | `input_resolution_diagnostic.py` |
| `tradeoff` | size and single-thread latency of the seed-0 model of Experiments 1-4 | `build_tradeoff_table.py` |
| `engines` | the checkpoints of Experiments 1-4 re-evaluated with the `x86`, `onednn` and `qnnpack` engines (an experiment without results is skipped; `--experiments` selects others) | `evaluate_checkpoint_metrics.py` |
| `sweep` | Experiment 4 for rescaling factors from 1e2 to 1e8 (seed 0, `split_0`); `--sweep_seeds 0 1 2 3 4` runs it for each seed on its own split, in `scale_sweep/seed_<s>/`, and `--keep_batchnorm --consistent_weight_quantizer` give it the main protocol | `scale_factor_sweep.py` |

A stage whose log already exists is not run again (nothing is overwritten); use another `--out_dir` or move the log away. `post_training_quantization.py` prints precision, recall, FPR and F1 of the FP32 and of the quantized model next to the accuracy.

## 6. Tables

The tables of the paper are built from the files above. Both table scripts take the datasets as `NAME=ROOT[,MODELS_DIR]`
(`ROOT` = `<data>/<dataset>/balanced_binary`; `MODELS_DIR` = `compressed_models`, `compressed_models_bnfold` for the BatchNorm-folded runs with the default weight
quantizer, or `compressed_models_consistent` for the main protocol, which is the one of the three datasets in the paper):

```bash
python scripts/build_metrics_table.py --dataset CICIDS2017_improved=<data>/CICIDS2017_improved/balanced_binary \
    UNSW_NB15=<data>/UNSW_NB15/balanced_binary,compressed_models_bnfold TON_IoT=<data>/TON_IoT/balanced_binary --output_dir <tables>
python scripts/build_preprocessing_table.py --dataset <the same datasets> --output_dir <tables>
```

* `build_metrics_table.py`: recall, FPR and F1 of the FP32 and INT8 models of every experiment (mean +/- std over the seeds), the precision they imply
  at other attack prevalences, and the classical baselines, from `multiseed_exp<N>_results.csv` and `baselines/split_<seed>/`. The FPR of a baseline
  whose CSV has no confusion counts is derived with the real share of malicious flows of its test set (`split_info.json`).
* `build_preprocessing_table.py` (Experiments 3, 4, 6, 7 and 8): the same metrics per input representation, the number of seeds whose INT8 model
  loses more than 2 points, and the paired comparisons of Experiment 4 with each alternative (seed by seed, since seed *i* is trained and tested on
  `split_<i>`): mean difference with its 95 % interval, median, seeds ahead, paired t-test, exact Wilcoxon test and Holm-adjusted p.
* `build_validation_test_table.py`: the best validation accuracy of every FP32 and QAT training next to its test accuracy, and the
  experiments ranked by each (`--experiments`, default 3 4 6 7 8; all seven of the main protocol with `--experiments 1 2 3 4 6 7 8`), so that a reader can see whether a choice made on the validation set is the one the test set would make. `run_multiseed.py`
  stores `normal_val_accuracy` and `qat_val_accuracy` in the CSV of every new run (the `Restored best checkpoint (val_accuracy=...)` line of the log);
  for older CSVs the script parses them from the execution logs next to them. The validation accuracy is the maximum over the epochs (selection-biased
  upwards) and, for QAT, that of the fake-quantized model during training, not of the INT8 model.
* The trade-off table comes from `analyses/tradeoff_table_*.csv` (its AutoGluon accuracy is that of a run with the original input), the AutoGluon/replica
  agreement from `analyses/functional_equivalence_exp<N>.csv`, and the on-device evaluation from the seed-0 checkpoints of Experiment 4
  (`examples/IoT_test/m5stack_ids_eval/`).
