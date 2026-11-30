"""
Validation and test accuracy side by side, for any number of datasets (finding SCI-005: design decisions must not rest on the test set alone).

For every experiment: the best validation accuracy of the FP32 training and of the QAT training of each run (the epoch the training restores), and the
test accuracy of the FP32 model, of the fake-quantized QAT model and of the INT8 model, as mean +/- std over the seeds. Then, per dataset and for the FP32
and the INT8 model, the experiments ranked by validation and by test accuracy, so that it can be read whether the experiment a reader would pick from the
validation set is the one the test set would pick.

What the numbers are:
  * validation accuracy = the maximum over the epochs of the accuracy on validation.csv (the training restores that epoch), so it is selection-biased
    upwards by construction; it is NOT an independent estimate. For QAT it is that of the fake-quantized model during the QAT training (observers frozen
    while validating; in logs without the line "Validation with the observers frozen" they kept updating during the validation), not of the converted
    INT8 model, which has no validation measurement.
  * test accuracy = the one of the execution log (the INT8 one with the engine recorded there, onednn by default).
  * the validation accuracy is read from the multiseed CSV when it has the columns, otherwise parsed from the execution logs next to it (older runs).
Nothing is trained or selected here; the table only shows both numbers.

Usage:
    python scripts/build_validation_test_table.py \
        --dataset CICIDS2017_improved=<data>/CICIDS2017_improved/balanced_binary,compressed_models_qatfp32 \
                  UNSW_NB15=<data>/UNSW_NB15/balanced_binary,compressed_models_bnfold \
        [--experiments 3 4 6 7 8] [--output_dir <dir for validation_test_table.csv and .md>]
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from utils.experiments import EXPERIMENTS  # noqa: E402
from utils.results import load_multiseed, parse_dataset, with_validation  # noqa: E402

DEFAULT_EXPERIMENTS = [3, 4, 6, 7, 8]
# column of the multiseed CSV for each quantity of the table
QUANTITIES = (('fp32_val', 'normal_val_accuracy'), ('fp32_test', 'normal_test_accuracy'),
              ('qat_val', 'qat_val_accuracy'), ('qat_sim_test', 'qat_fake_accuracy'), ('int8_test', 'qat_test_accuracy'))
RANKINGS = (('FP32', 'fp32_val', 'fp32_test'),
            ('QAT (validation of the fake-quantized model, test of the INT8 model)', 'qat_val', 'int8_test'))


def summarize(runs, name, experiment):
    row = {'dataset': name, 'experiment': experiment, 'label': EXPERIMENTS[experiment][0], 'n_seeds': len(runs)}
    for key, column in QUANTITIES:
        values = runs[column].dropna() if column in runs else pd.Series(dtype=float)
        row[f'{key}_mean'] = values.mean() if len(values) else float('nan')
        row[f'{key}_std'] = values.std() if len(values) > 1 else float('nan')
        row[f'{key}_n'] = len(values)
    return row


def cell(row, key):
    mean, std = row[f'{key}_mean'], row[f'{key}_std']
    if pd.isna(mean):
        return 'n/a'
    return f'{mean:.2f} ± {std:.2f}' if not pd.isna(std) else f'{mean:.2f}'


def signed(value):
    return 'n/a' if pd.isna(value) else f'{value:+.2f}'


def ranks(table, key):
    """Position (1 = best) of each experiment by the mean of `key`; an experiment without a value ranks last."""
    return table[f'{key}_mean'].rank(ascending=False, method='min', na_option='bottom').astype(int)


def render(table):
    lines = ['| Dataset | Experiment | FP32 val | FP32 test | QAT val (fake-quant., best epoch) | QAT test (fake-quant.) | QAT test (INT8) | val − test (FP32) | val − test (QAT fake-quant.) |',
             '|---|---|---|---|---|---|---|---|---|']
    for _, row in table.iterrows():
        lines.append(f"| {row['dataset']} | {row['label']} | {cell(row, 'fp32_val')} | {cell(row, 'fp32_test')} | {cell(row, 'qat_val')} | {cell(row, 'qat_sim_test')} | "
                     f"{cell(row, 'int8_test')} | {signed(row['fp32_val_mean'] - row['fp32_test_mean'])} | {signed(row['qat_val_mean'] - row['qat_sim_test_mean'])} |")
    lines += ['', '## Experiments ranked by validation and by test accuracy (1 = best mean over the seeds)', '',
              '| Dataset | Model | Ranking by validation | Ranking by test | Same best experiment? |', '|---|---|---|---|---|']
    for name, group in table.groupby('dataset', sort=False):
        for model, val_key, test_key in RANKINGS:
            if group[f'{val_key}_mean'].isna().all() or group[f'{test_key}_mean'].isna().all():
                continue
            group = group.assign(rank_val=ranks(group, val_key), rank_test=ranks(group, test_key))
            by_val = ' > '.join(group.sort_values(['rank_val', 'experiment'])['label'])
            by_test = ' > '.join(group.sort_values(['rank_test', 'experiment'])['label'])
            best_val = sorted(group.loc[group.rank_val == 1, 'label'])
            best_test = sorted(group.loc[group.rank_test == 1, 'label'])
            same = 'yes' if best_val == best_test else f"no ({'/'.join(best_val)} by validation, {'/'.join(best_test)} by test)"
            lines.append(f'| {name} | {model} | {by_val} | {by_test} | {same} |')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description='Validation and test accuracy side by side')
    parser.add_argument('--dataset', type=str, nargs='+', required=True, metavar='NAME=ROOT[,MODELS_DIR]')
    parser.add_argument('--experiments', type=int, nargs='+', default=DEFAULT_EXPERIMENTS, choices=sorted(EXPERIMENTS))
    parser.add_argument('--output_dir', type=str, default=None, help='also write validation_test_table.csv and validation_test_table.md here')
    args = parser.parse_args()
    try:
        datasets = [parse_dataset(spec) for spec in args.dataset]
    except ValueError as error:
        parser.error(str(error))
    sys.stdout.reconfigure(encoding='utf-8')

    rows = []
    for name, root, models_dir in datasets:
        for experiment in args.experiments:
            runs = load_multiseed(root, models_dir, experiment)
            if runs is None:
                continue
            rows.append(summarize(with_validation(runs, root, models_dir, experiment), name, experiment))
    if not rows:
        raise SystemExit('no results found: nothing to tabulate')
    table = pd.DataFrame(rows)
    text = render(table)
    print(text)
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        table.to_csv(os.path.join(args.output_dir, 'validation_test_table.csv'), index=False)
        with open(os.path.join(args.output_dir, 'validation_test_table.md'), 'w', encoding='utf-8') as handle:
            handle.write(text)
        print(f'written to {args.output_dir}')


if __name__ == '__main__':
    main()
