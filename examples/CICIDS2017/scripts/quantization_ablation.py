"""
Which part of the quantization costs accuracy? Evaluation only: nothing is trained and nothing in the results folder is changed.

For every run (experiment, seed) it takes the FP32 network that the QAT of that run started from (normal_pytorch_model_exp<N>.pth, the folded one for
the BatchNorm protocols), the test split of that seed with the input transformation of the experiment, and measures its test accuracy:

  fp32             the network as it is (it must reproduce the accuracy of the log of the run: fp32_log)
  input8           only the input rounded to the uint8 grid that the QAT model of the run uses (read from its INT8 checkpoint, keys quant.scale and
                   quant.zero_point; when the checkpoint is missing, the grid of the training range of the inputs), everything else in float
  weights8         only the Linear weights rounded to the symmetric int8 grid of the post-training conversion (scale max|W| / 127.5), the rest in float
  input8_weights8  both of them
  ptq_int8         the real post-training INT8 model of that FP32 network (what post_training_quantization.py builds: calibration on training
                   batches, PyTorch's own conversion, integer kernels): input, weights and activations all quantized, with no QAT
  qat_sim, qat_int8   what the log of the run says about its QAT model (fake-quantized and converted)

Reading it: if input8 already falls to the level of qat_int8, the 8-bit input grid is what the QAT model cannot get past, whatever the training does;
if fp32 -> input8_weights8 loses little and ptq_int8 loses little while qat_int8 loses a lot, the loss is in the QAT training; the gap between
input8_weights8 and ptq_int8 is what the activations between layers cost. These are accuracies of ONE FP32 network per run (no retraining), so they
describe those networks, not every network the experiment could produce.

Status: written and covered by unit tests on synthetic data (tests/test_pipeline.py); NOT yet run on real results, so no number in the paper comes from it.

Usage (CPU only, one job through cluster/run_python.sbatch):
    python scripts/quantization_ablation.py --predictor_path <data>/balanced_binary/split_0/automl_search \
        --data_dir_template "<data>/balanced_binary/split_{seed}" --models_dir <data>/balanced_binary/compressed_models_consistent \
        --experiments 3 4 6 7 8 --seeds 0 1 2 3 4 --output_csv <data>/balanced_binary/analyses_ablation/quantization_ablation.csv
"""
import argparse
import copy
import os
import re

import pandas as pd
import torch
import torch.quantization as tq
from autogluon.tabular import TabularPredictor

from autogluon_to_pytorch_qat import (AutoReplicatedNN, QATWrapper, create_dataloaders, get_model_architecture, load_data, set_all_seeds)
from post_training_quantization import calibrate
from run_analyses import input_flags
from utils.common import patch_stale_predictor
from utils.cpu_loading import allow_cpu_loading
from utils.experiments import EXPERIMENTS, experiment_number
from utils.preprocessing import apply_preprocessing
from utils.quantization import (DEFAULT_ENGINE, read_input_grid, round_to_uint8_grid, set_quantized_engine, uint8_grid_from_range,
                                with_int8_weights)

COLUMNS = ['fp32', 'input8', 'weights8', 'input8_weights8', 'ptq_int8', 'qat_sim', 'qat_int8']


def accuracy(model, loader, transform=None):
    """Test accuracy in percent; `transform` is applied to every batch of inputs first."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            if transform is not None:
                inputs = transform(inputs)
            correct += int((model(inputs).argmax(dim=1) == labels).sum())
            total += len(labels)
    return 100.0 * correct / total


def logged_accuracies(models_dir, run):
    """(FP32, fake-quantized QAT, converted QAT) test accuracies, in percent, that the log of the run reports (None where it does not)."""
    path = os.path.join(models_dir, f'execution_log_exp{run}.txt')
    if not os.path.isfile(path):
        return None, None, None
    with open(path, encoding='utf-8', errors='replace') as handle:
        text = handle.read()

    def find(pattern):
        match = re.search(pattern, text)
        return float(match.group(1)) if match else None
    return (find(r'Accuracy of the normal model on the test dataset: ([0-9.]+)%'),
            find(r'before conversion \(fake quantization\) on the test dataset: ([0-9.]+)%'),
            find(r'Accuracy of the QAT model on the test dataset: ([0-9.]+)%'))


def main():
    parser = argparse.ArgumentParser(description='Accuracy of the FP32 network of each run with only the input, only the weights, or everything quantized')
    parser.add_argument('--predictor_path', type=str, required=True, help='AutoGluon predictor of split_0 (the network topology)')
    parser.add_argument('--data_dir_template', type=str, required=True, help='split of each seed, e.g. <data>/balanced_binary/split_{seed}')
    parser.add_argument('--models_dir', type=str, required=True,
                        help='folder with the checkpoints and logs of the runs (e.g. compressed_models_qatfp32)')
    parser.add_argument('--experiments', type=int, nargs='+', default=[3, 4, 6, 7, 8], help='numbered experiments of utils/experiments.py (not 5)')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument('--output_csv', type=str, required=True)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--calibration_batches', type=int, default=20, help='training batches that calibrate the post-training INT8 model')
    parser.add_argument('--engine', type=str, default=DEFAULT_ENGINE, choices=['onednn', 'x86', 'fbgemm', 'qnnpack'],
                        help='torch.backends.quantized.engine that runs the post-training INT8 model (default onednn)')
    args = parser.parse_args()
    for experiment in args.experiments:
        if experiment not in EXPERIMENTS or experiment == 5:
            parser.error(f'experiment {experiment} is not available here (use the numbers of utils/experiments.py, without 5: it prunes features)')

    print(f'Quantized engine: {set_quantized_engine(args.engine)}')
    allow_cpu_loading()
    predictor = TabularPredictor.load(args.predictor_path, require_version_match=False, require_py_version_match=False)
    patch_stale_predictor(predictor)
    device = torch.device('cpu')

    rows = []
    for experiment in args.experiments:
        flags = input_flags(experiment)
        scale_close_to_zero = '--scale_close_to_zero' in flags
        preprocess = flags[flags.index('--preprocess') + 1] if '--preprocess' in flags else 'none'
        for seed in args.seeds:
            run = experiment_number(experiment, seed)
            fp32_path = os.path.join(args.models_dir, f'normal_pytorch_model_exp{run}.pth')
            if not os.path.isfile(fp32_path):
                print(f'WARNING: no {fp32_path}: run {run} skipped')
                continue
            set_all_seeds(seed)
            train_data, test_data, val_data = load_data(args.data_dir_template.format(seed=seed), scale_close_to_zero, 1e6)
            train_data, test_data, val_data = apply_preprocessing(train_data, test_data, val_data, preprocess)
            train_loader, test_loader, _ = create_dataloaders(train_data, test_data, val_data, args.batch_size)
            architecture, _, input_feature_size = get_model_architecture(predictor, len(train_data.columns) - 2)

            model = AutoReplicatedNN(architecture, input_feature_size)
            model.load_state_dict(torch.load(fp32_path, map_location='cpu', weights_only=False))
            model.eval()

            grid = read_input_grid(os.path.join(args.models_dir, f'qat_pytorch_model_exp{run}.pth'))
            grid_source = 'qat_checkpoint'
            if grid is None:
                features = train_data.drop(columns=['Label', 'ID']).values
                grid = uint8_grid_from_range(features.min(), features.max())
                grid_source = 'train_range'
            scale, zero_point = grid
            to_grid = lambda inputs: round_to_uint8_grid(inputs, scale, zero_point)       # noqa: E731

            int8_weights_model = with_int8_weights(model)
            set_all_seeds(seed)                                                           # the calibration batches come from a shuffled loader
            ptq_model = QATWrapper(copy.deepcopy(model))
            ptq_model.eval()
            ptq_model.qconfig = tq.get_default_qconfig('qnnpack')
            tq.prepare(ptq_model, inplace=True)
            calibrate(ptq_model, train_loader, device, args.calibration_batches)
            tq.convert(ptq_model, inplace=True)

            fp32_log, qat_sim, qat_int8 = logged_accuracies(args.models_dir, run)
            row = {'experiment': experiment, 'seed': seed, 'run': run, 'input_scale': scale, 'input_zero_point': zero_point, 'input_grid_source': grid_source,
                   'fp32': accuracy(model, test_loader),
                   'input8': accuracy(model, test_loader, to_grid),
                   'weights8': accuracy(int8_weights_model, test_loader),
                   'input8_weights8': accuracy(int8_weights_model, test_loader, to_grid),
                   'ptq_int8': accuracy(ptq_model, test_loader),
                   'fp32_log': fp32_log, 'qat_sim': qat_sim, 'qat_int8': qat_int8}
            rows.append(row)
            note = ''
            if fp32_log is not None and abs(row['fp32'] - fp32_log) > 0.05:
                note = f'   WARNING: the FP32 accuracy differs from the log ({fp32_log:.2f}%) by more than 0.05 points'
            print(f"exp {experiment} seed {seed}: fp32 {row['fp32']:.2f}  input8 {row['input8']:.2f}  weights8 {row['weights8']:.2f}  "
                  f"input8+weights8 {row['input8_weights8']:.2f}  ptq_int8 {row['ptq_int8']:.2f}  | log: qat_sim "
                  f"{'n/a' if qat_sim is None else format(qat_sim, '.2f')}  qat_int8 {'n/a' if qat_int8 is None else format(qat_int8, '.2f')}  "
                  f"[input grid {grid_source}: scale {scale:.5g}, zero point {zero_point}]{note}", flush=True)

    if not rows:
        raise SystemExit('no run was evaluated (check --models_dir, --experiments and --seeds)')
    table = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
    table.to_csv(args.output_csv, index=False)
    print(f'\nPer-run results written to {args.output_csv}')
    print('\nMean +/- std over the seeds, in percent (std is empty with one seed):')
    summary = table.groupby('experiment')[COLUMNS].agg(['mean', 'std'])
    with pd.option_context('display.width', 250, 'display.max_columns', 30, 'display.float_format', '{:.2f}'.format):
        print(summary.to_string())


if __name__ == '__main__':
    main()
