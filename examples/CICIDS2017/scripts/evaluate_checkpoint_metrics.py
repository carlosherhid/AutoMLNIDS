"""
Precision / recall (TPR) / FPR / F1 for the multi-seed checkpoints of Experiments 1-4 (--experiments), evaluated on the test set of each
seed's own split. The logs already carry these metrics for the engine the models were trained with; this script re-evaluates the
checkpoints, which is how a different quantized engine is compared (--engine).
Usage:
    python scripts/evaluate_checkpoint_metrics.py --predictor_path <predictor_dir> \
        --data_dir_template "<data>/balanced_binary/split_{seed}" --logs_dir <logs_dir> \
        --output_csv <output_csv> [--engine onednn] [--experiments 1 2 3 4]
    (--important_features_file <features_file> is needed only for Experiment 5, which is retired). An experiment without results in --logs_dir is
    skipped with a warning. The output file must not exist.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from autogluon.tabular import TabularPredictor
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(__file__))
from autogluon_to_pytorch_qat import evaluate_model_detailed, get_model_architecture  # noqa: E402
from build_tradeoff_table import try_load_checkpoint  # noqa: E402
from utils.preprocessing import rescale_near_zero  # noqa: E402
from utils.quantization import DEFAULT_ENGINE, set_quantized_engine  # noqa: E402
from utils.experiments import EXPERIMENTS, PAPER_EXPERIMENTS, RESCALES, SELECTS_FEATURES  # noqa: E402
from utils.cpu_loading import allow_cpu_loading  # noqa: E402

# experiments this script can score: the input is the one of the CSVs, rescaled near zero or with the features selected (not an alternative representation)
SUPPORTED = [base for base, (_, _, flags) in EXPERIMENTS.items() if '--preprocess' not in flags.split()]


def available_experiments(logs_dir, bases):
    """The experiments of `bases` that have results (multiseed_exp<N>_results.csv) in `logs_dir`; the others are reported and skipped."""
    found = []
    for base in bases:
        if os.path.exists(os.path.join(logs_dir, f'multiseed_exp{base}_results.csv')):
            found.append(base)
        else:
            print(f'WARNING: no results of experiment {base} in {logs_dir}: skipped')
    return found


def load_test_features(data_dir, rescale, selected_features_file, scale_factor):
    """Same inputs as autogluon_to_pytorch_qat.py's load_data()/prune_features(), in memory
    (load_data() only writes its modified copies when asked to, and not here)."""
    test = pd.read_csv(os.path.join(data_dir, 'test.csv'))
    labels = LabelEncoder().fit_transform(test['Label'])
    features = test.drop(columns=['ID', 'Label'])
    if rescale:
        features = rescale_near_zero(features, scale_factor)
    if selected_features_file:
        keep = pd.read_csv(selected_features_file, header=None).iloc[:, 0].tolist()
        features = features.copy()
        features[[c for c in features.columns if c not in keep]] = 0
    return features.values.astype(np.float32), labels


def main():
    parser = argparse.ArgumentParser(description='Detailed metrics for the multi-seed checkpoints')
    parser.add_argument('--predictor_path', type=str, required=True)
    parser.add_argument('--data_dir', type=str, default=None, help='one split used by every seed')
    parser.add_argument('--data_dir_template', type=str, default=None, help='one split per seed, e.g. <data>/balanced_binary/split_{seed}')
    parser.add_argument('--logs_dir', type=str, required=True, help='compressed_models/ with the checkpoints and multiseed CSVs')
    parser.add_argument('--important_features_file', type=str, default=None, help='needed only for Experiment 5 (retired)')
    parser.add_argument('--experiments', type=int, nargs='+', default=list(PAPER_EXPERIMENTS), choices=SUPPORTED)
    parser.add_argument('--output_csv', type=str, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--scale_factor', type=float, default=1e6)
    parser.add_argument('--engine', type=str, default=DEFAULT_ENGINE,
                        help='torch.backends.quantized.engine used to convert and run the QAT models (default: onednn, as in the training script)')
    args = parser.parse_args()
    if (args.data_dir is None) == (args.data_dir_template is None):
        parser.error('give exactly one of --data_dir and --data_dir_template')
    if any(base in SELECTS_FEATURES for base in args.experiments) and not args.important_features_file:
        parser.error('Experiment 5 selects features: give --important_features_file')
    if os.path.exists(args.output_csv):
        parser.error(f'{args.output_csv} already exists: nothing is overwritten')
    bases = available_experiments(args.logs_dir, args.experiments)
    if not bases:
        parser.error(f'none of the experiments {args.experiments} has results in {args.logs_dir}')

    def data_dir_of(seed):
        return args.data_dir_template.format(seed=seed) if args.data_dir_template else args.data_dir

    engine = set_quantized_engine(args.engine)
    print(f'quantized engine: {engine} (supported: {torch.backends.quantized.supported_engines})')

    allow_cpu_loading()
    predictor = TabularPredictor.load(
        args.predictor_path, require_version_match=False, require_py_version_match=False)
    n_features = pd.read_csv(os.path.join(data_dir_of(args.seeds[0]), 'test.csv'), nrows=1).shape[1] - 2  # minus ID, Label
    architecture, _, input_feature_size = get_model_architecture(predictor, n_features)

    rows, mismatches = [], 0
    for base in bases:
        paper_name, rescale, select = EXPERIMENTS[base][0], base in RESCALES, base in SELECTS_FEATURES
        logged = pd.read_csv(os.path.join(args.logs_dir, f'multiseed_exp{base}_results.csv')).set_index('seed')

        for seed in args.seeds:
            X, y = load_test_features(data_dir_of(seed), rescale, args.important_features_file if select else None, args.scale_factor)
            loader = DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y, dtype=torch.long)), batch_size=8192)
            experiment_number = 100000 + base * 100 + seed
            for kind in ('normal', 'qat'):
                path = os.path.join(args.logs_dir, f'{kind}_pytorch_model_exp{experiment_number}.pth')
                model = try_load_checkpoint(path, kind, architecture, input_feature_size)
                metrics = evaluate_model_detailed(model, loader, torch.device('cpu'))

                expected = logged.loc[seed, f'{kind}_test_accuracy']
                if abs(metrics['accuracy'] * 100 - expected) > 0.011:
                    mismatches += 1
                    if mismatches <= 5:  # a different engine is expected to differ from the logs for QAT models
                        print(f'WARNING: {paper_name} seed {seed} {kind}: recomputed accuracy '
                              f'{metrics["accuracy"] * 100:.2f}% != logged {expected:.2f}%')
                rows.append({'experiment_base': base, 'paper_experiment': paper_name, 'seed': seed,
                             'model': kind, 'engine': engine, 'logged_accuracy': expected / 100, **metrics})
            print(f'{paper_name} seed {seed}: done')

    df = pd.DataFrame(rows)
    df.to_csv(args.output_csv, index=False)
    print(f'\nSaved {len(df)} rows to {args.output_csv} ({mismatches} accuracy mismatches vs. the logs)')
    summary = df.groupby(['paper_experiment', 'model'])[['accuracy', 'logged_accuracy', 'recall', 'fpr', 'f1']].agg(['mean', 'std'])
    print(summary.to_string(float_format=lambda v: f'{v:.5f}'))


if __name__ == '__main__':
    main()
