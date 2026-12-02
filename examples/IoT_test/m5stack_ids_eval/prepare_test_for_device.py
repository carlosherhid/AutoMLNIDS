"""
Prepares the test split of a dataset (data/test.csv, written by dataset_creator.py: an ID column, the Min-Max features and a Label column) as the
CSV that the board scripts read: the features and the label in the last column, no header and no ID.

    python prepare_test_for_device.py                          # data/test_device.csv: the Min-Max rows as they are ("raw")
    python prepare_test_for_device.py --rescale --rows 1000    # data/test_device_scaled_1000.csv: first 1000 rows, near-zero rescaling applied

Which file goes where:
  * raw rows (data/test_device.csv): the sketches of device_bench/ (they rescale on the board, Equation 2), device_bench/reference_predictions.py
    and device_bench/make_bench_samples.py;
  * rescaled rows (--rescale, files test_device_scaled*.csv): the sketches arduino_m5_ids_normal_exp6 and arduino_m5_ids_int8, run_serial_eval.py
    and `export_qat_int8.py --check_csv`. These expect the features already rescaled, as the network of Experiment 4 was trained.

--rescale applies Equation 2 in float32, exactly as the firmware and reference_predictions.py do: x' = 1e6 * x if |x| < 1e-6, x otherwise.
Without --rescale the output is the input with the ID column dropped, unchanged.
"""
import argparse
import os

import numpy as np
import pandas as pd

RESCALE_BELOW = np.float32(1e-6)
RESCALE_FACTOR = np.float32(1e6)


def rescale_f32(x):
    """Equation 2 in float32, as in the firmware: x' = 1e6 * x if |x| < 1e-6."""
    x = np.asarray(x).astype(np.float32)
    return np.where(np.abs(x) < RESCALE_BELOW, x * RESCALE_FACTOR, x).astype(np.float32)


def default_output(rescale, rows):
    """data/test_device.csv, with `_scaled` when the rows are rescaled and `_<rows>` when only the first rows are kept (so that no option writes over
    the raw file that the benchmark reads)."""
    return 'data/test_device' + ('_scaled' if rescale else '') + (f'_{rows}' if rows else '') + '.csv'


def prepare(df, rescale=False):
    """The device rows of a test frame: the features (rescaled if asked) followed by the label."""
    features = df.drop(columns=['ID', 'Label'])
    out = features.copy()
    if rescale:
        out = pd.DataFrame(rescale_f32(features.values), columns=features.columns, index=features.index)
    out['Label'] = df['Label']
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description='Prepare the test split as the headerless CSV the board scripts read')
    parser.add_argument('--input', default='data/test.csv', help='test split written by dataset_creator.py (ID, features, Label)')
    parser.add_argument('--output', default=None, help='default: data/test_device.csv, with _scaled and _<rows> added when --rescale or --rows is used')
    parser.add_argument('--rescale', action='store_true', help='apply the near-zero rescaling (Equation 2) in float32, for the sketches that do not do it')
    parser.add_argument('--rows', type=int, default=None, help='keep only the first N rows')
    args = parser.parse_args(argv)
    if args.rows is not None and args.rows < 1:
        parser.error('--rows must be at least 1')

    output = args.output or default_output(args.rescale, args.rows)
    if os.path.normcase(os.path.abspath(output)) == os.path.normcase(os.path.abspath(args.input)):
        parser.error('the output would overwrite the input')

    out = prepare(pd.read_csv(args.input, nrows=args.rows), rescale=args.rescale)
    os.makedirs(os.path.dirname(output) or '.', exist_ok=True)
    out.to_csv(output, index=False, header=False)

    print(f'Written: {output}')
    print('Shape:', out.shape)


if __name__ == '__main__':
    main()
