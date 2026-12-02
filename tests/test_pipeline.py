"""
Tests of the parts of the pipeline that run on a CPU without AutoGluon, a GPU or the real datasets: the data splits, the tables, the exporters and
their guard, and the consistency of the experiment definitions. They use small synthetic data and take about a minute.

    python -m unittest discover -s tests -v
"""
import ast
import copy
import importlib.util
import itertools
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'examples' / 'CICIDS2017' / 'scripts'
DEVICE = ROOT / 'examples' / 'IoT_test' / 'm5stack_ids_eval'
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(DEVICE))


def run(command, **kwargs):
    return subprocess.run([str(c) for c in command], capture_output=True, text=True, **kwargs)


def synthetic_unsw_files(directory, n_files=2, seed=0):
    """UNSW-NB15-like CSV files (label 0 = benign, `id` and `attack_cat` columns, heavy-tailed features, some exact duplicates)."""
    rng = np.random.default_rng(seed)
    os.makedirs(directory, exist_ok=True)
    for part in range(n_files):
        n_benign, n_attack = 1500, 600
        rows = []
        for label, n in ((0, n_benign), (1, n_attack)):
            shift = 0.0 if label == 0 else 1.2
            frame = pd.DataFrame({f'f{i}': rng.lognormal(mean=shift * (i % 3), sigma=1.5, size=n) for i in range(8)})
            frame['tiny'] = rng.choice([1e-7, 3e-7, 1.0, 5.0], size=n)           # values below the near-zero threshold
            frame['attack_cat'] = 'Normal' if label == 0 else rng.choice(['DoS', 'Fuzzers'], size=n)
            frame['label'] = label
            rows.append(frame)
        data = pd.concat(rows, ignore_index=True)
        data = pd.concat([data, data.sample(60, random_state=seed)], ignore_index=True)       # exact duplicates
        data.insert(0, 'id', range(len(data)))
        data.sample(frac=1.0, random_state=seed + part).to_csv(os.path.join(directory, f'UNSW_NB15_part{part + 1}.csv'), index=False)


def feature_rows(frame):
    features = [c for c in frame.columns if c not in ('ID', 'Label')]
    return set(map(tuple, frame[features].round(12).itertuples(index=False, name=None)))


class DatasetCreatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.directory = os.path.join(cls.tmp, 'UNSW_NB15', 'original')
        synthetic_unsw_files(cls.directory)
        result = run([sys.executable, SCRIPTS / 'dataset_creator.py', '--directory', cls.directory, '--seeds', '0,1', '--cpus', '1', '--keep-attack-type'])
        assert result.returncode == 0, result.stderr[-2000:]
        cls.base = os.path.join(cls.tmp, 'UNSW_NB15', 'balanced_binary')
        cls.splits = {s: {part: pd.read_csv(os.path.join(cls.base, f'split_{s}', f'{part}.csv'))
                          for part in ('train', 'validation', 'test', 'finetune')} for s in (0, 1)}

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_splits_do_not_share_rows(self):
        for seed, parts in self.splits.items():
            rows = {name: feature_rows(frame) for name, frame in parts.items()}
            for a, b in itertools.combinations(rows, 2):
                self.assertFalse(rows[a] & rows[b], f'split_{seed}: {a} and {b} share feature vectors')

    def test_no_duplicates_inside_a_split(self):
        for parts in self.splits.values():
            for name, frame in parts.items():
                features = [c for c in frame.columns if c not in ('ID', 'Label')]
                self.assertFalse(frame[features].duplicated().any(), name)

    def test_min_max_is_fitted_on_the_training_part(self):
        for seed, parts in self.splits.items():
            features = [c for c in parts['train'].columns if c not in ('ID', 'Label')]
            train = parts['train'][features]
            self.assertTrue(np.allclose(train.min().values, 0) and np.allclose(train.max().values, 1))
            for name in ('validation', 'test', 'finetune'):
                other = parts[name][features]
                self.assertTrue((other.values >= 0).all() and (other.values <= 1).all(), f'{name} of split_{seed} is not clipped to [0, 1]')

    def test_row_id_carries_no_information_about_the_class(self):
        train = self.splits[0]['train']
        correlation = pd.Series(train['ID']).corr(train['Label'], method='spearman')
        self.assertLess(abs(correlation), 0.1)

    def test_classes_are_balanced_and_split_info_is_written(self):
        info = json.load(open(os.path.join(self.base, 'split_0', 'split_info.json')))
        for part in ('train', 'validation', 'test', 'finetune'):
            counts = info['splits'][part]
            self.assertAlmostEqual(counts['attack_rows'] / counts['rows'], 0.5, delta=0.02)
        self.assertEqual(info['files_in_reading_order'], ['UNSW_NB15_part1.csv', 'UNSW_NB15_part2.csv'])
        self.assertTrue((self.splits[0]['test'].columns == self.splits[0]['train'].columns).all())

    def test_every_seed_has_its_own_split(self):
        self.assertFalse(self.splits[0]['test'].equals(self.splits[1]['test']))

    def test_same_input_gives_the_same_splits_and_file_order_matters(self):
        def create(name, extra=()):
            directory = os.path.join(self.tmp, name, 'UNSW_NB15', 'original')
            shutil.copytree(self.directory, directory)
            result = run([sys.executable, SCRIPTS / 'dataset_creator.py', '--directory', directory, '--seeds', '0', '--cpus', '1', *extra])
            self.assertEqual(result.returncode, 0, result.stderr[-1500:])
            return pd.read_csv(os.path.join(self.tmp, name, 'UNSW_NB15', 'balanced_binary', 'split_0', 'test.csv')), result
        again, _ = create('again')
        self.assertTrue(again.equals(self.splits[0]['test']), 'the same files and seed must give identical splits')
        reordered, _ = create('reordered', ['--file-order', 'UNSW_NB15_part2.csv,UNSW_NB15_part1.csv'])
        self.assertFalse(reordered.equals(self.splits[0]['test']), 'another file order is another row order, hence other splits')
        explicit, _ = create('explicit', ['--file-order', 'UNSW_NB15_part1.csv,UNSW_NB15_part2.csv'])
        self.assertTrue(explicit.equals(self.splits[0]['test']), 'the default order is the alphabetical one')

    def test_wrong_file_order_is_rejected(self):
        directory = os.path.join(self.tmp, 'wrong', 'UNSW_NB15', 'original')
        shutil.copytree(self.directory, directory)
        result = run([sys.executable, SCRIPTS / 'dataset_creator.py', '--directory', directory, '--seeds', '0', '--cpus', '1', '--file-order', 'a.csv,b.csv'])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('--file-order must name every CSV file', result.stderr)


class ResultTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.root = os.path.join(cls.tmp, 'DS', 'balanced_binary')
        rng = np.random.default_rng(1)
        for seed in range(5):
            split = os.path.join(cls.root, f'split_{seed}')
            os.makedirs(split)
            json.dump({'splits': {'test': {'rows': 1000, 'attack_rows': 300}}, 'features': ['a']}, open(os.path.join(split, 'split_info.json'), 'w'))
            base = os.path.join(cls.root, 'baselines', f'split_{seed}')
            os.makedirs(base)
            # accuracy and recall of a test set with 30 % of malicious flows and a false-positive rate of exactly 5 %
            recall, fpr, share = 0.9, 0.05, 0.3
            accuracy = share * recall + (1 - share) * (1 - fpr)
            pd.DataFrame([{'model': 'random_forest', 'accuracy': accuracy, 'precision': 0.8, 'recall': recall, 'f1': 0.85}]).to_csv(
                os.path.join(base, 'baselines_classical_ml_results.csv'), index=False)
        models = os.path.join(cls.root, 'compressed_models')
        os.makedirs(models)
        # experiment -> shift of the INT8 accuracy; the seed-to-seed noise is shared, and every run has a little noise of its own (a paired t-test
        # needs differences with some variance), so the paired differences are the shifts up to about 0.01
        noise = rng.normal(0, 0.2, 5)
        for experiment, shift in {3: 0.0, 4: -1.0, 6: -2.0, 7: 0.5, 8: 0.25}.items():
            rows = []
            for seed in range(5):
                rows.append({'seed': seed, 'normal_test_accuracy': 90 + noise[seed],
                             'qat_test_accuracy': 89 + shift + noise[seed] + rng.normal(0, 0.01),
                             'normal_recall': 0.9, 'normal_fpr': 0.1, 'normal_f1': 0.9, 'qat_recall': 0.88, 'qat_fpr': 0.1 - shift / 100, 'qat_f1': 0.89})
            pd.DataFrame(rows).to_csv(os.path.join(models, f'multiseed_exp{experiment}_results.csv'), index=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_fpr_derivation_is_exact_for_any_prevalence(self):
        from utils.results import derive_fpr
        for share, recall, fpr in itertools.product((0.1, 0.3, 0.5, 0.9), (0.6, 0.95), (0.01, 0.2)):
            accuracy = share * recall + (1 - share) * (1 - fpr)
            self.assertAlmostEqual(derive_fpr(accuracy, recall, share), fpr, places=12)

    def test_dataset_argument(self):
        from utils.results import parse_dataset
        self.assertEqual(parse_dataset('A=/x/y'), ('A', '/x/y', 'compressed_models'))
        self.assertEqual(parse_dataset('A=/x/y,compressed_models_bnfold'), ('A', '/x/y', 'compressed_models_bnfold'))
        with self.assertRaises(ValueError):
            parse_dataset('no-equals-sign')

    def test_exact_wilcoxon_and_holm(self):
        from scipy import stats
        sys.argv = ['x']
        import build_preprocessing_table as bpt
        self.assertAlmostEqual(bpt.exact_wilcoxon_p(np.array([1., 2, 3, 4, 5])), 0.0625)
        rng = np.random.default_rng(3)
        for _ in range(50):
            d = rng.normal(size=int(rng.integers(3, 9)))
            self.assertAlmostEqual(bpt.exact_wilcoxon_p(d), stats.wilcoxon(d).pvalue, places=10)
        adjusted = bpt.holm([0.01, 0.04, 0.03, float('nan')])
        self.assertTrue(np.allclose(adjusted[:3], [0.03, 0.06, 0.06]) and np.isnan(adjusted[3]))

    def test_metrics_table_derives_the_baseline_fpr_with_the_real_share(self):
        out = os.path.join(self.tmp, 'metrics_out')
        result = run([sys.executable, SCRIPTS / 'build_metrics_table.py', '--dataset', f'DS={self.root}', '--output_dir', out])
        self.assertEqual(result.returncode, 0, result.stderr[-1500:])
        baselines = pd.read_csv(os.path.join(out, 'baselines_table.csv'))
        fpr = baselines[(baselines.metric == 'fpr') & (baselines.model == 'random_forest')].iloc[0]
        self.assertAlmostEqual(fpr['mean'], 0.05, places=9)
        self.assertEqual(fpr['n_splits'], 5)
        table = pd.read_csv(os.path.join(out, 'metrics_table.csv'))
        self.assertEqual(set(table.experiment), {3, 4, 6, 7, 8})            # experiments without a CSV are skipped with a warning
        self.assertIn('WARNING', result.stdout)

    def test_preprocessing_table_pairs_the_seeds(self):
        out = os.path.join(self.tmp, 'prep_out')
        result = run([sys.executable, SCRIPTS / 'build_preprocessing_table.py', '--dataset', f'DS={self.root}', '--output_dir', out])
        self.assertEqual(result.returncode, 0, result.stderr[-1500:])
        tests = pd.read_csv(os.path.join(out, 'preprocessing_tests.csv'))
        row = tests[(tests.alternative == 6) & (tests.metric == 'qat_acc')].iloc[0]       # proposed (4) - standardization (6) = -1.0 - (-2.0) = +1.0
        self.assertAlmostEqual(row['mean_diff'], 1.0, delta=0.05)
        self.assertEqual(row['ahead'], 5)
        self.assertAlmostEqual(row['p_wilcoxon'], 0.0625)
        self.assertEqual(len(tests), 12)                                    # 4 alternatives x 3 metrics, Holm-adjusted together
        self.assertTrue(tests['p_holm'].notna().sum() >= 1)


class ExporterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import torch.nn as nn
        from torch.quantization import convert, prepare_qat
        import export_qat_int8 as ex
        cls.tmp = tempfile.mkdtemp()
        torch.manual_seed(0)
        layers = nn.Sequential(nn.Linear(6, 8), nn.ReLU(), nn.Dropout(0.0), nn.Linear(8, 8), nn.ReLU(), nn.Dropout(0.0), nn.Linear(8, 2))
        net = ex.QATWrapper(ex.Base(layers))
        net.qconfig = torch.quantization.get_default_qat_qconfig('qnnpack')
        prepare_qat(net, inplace=True)
        net.train()
        for _ in range(30):
            net(torch.rand(64, 6))
        cls.checkpoint = os.path.join(cls.tmp, 'toy_qat.pth')
        torch.save(convert(net.eval()).state_dict(), cls.checkpoint)
        rng = np.random.default_rng(0)
        data = pd.DataFrame(rng.random((200, 6)))
        data['label'] = rng.integers(0, 2, 200)
        cls.check_csv = os.path.join(cls.tmp, 'check.csv')
        data.to_csv(cls.check_csv, header=False, index=False)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def export(self, *extra):
        return run([sys.executable, DEVICE / 'export_qat_int8.py', '--qat_model', self.checkpoint, '--output_header', os.path.join(self.tmp, 'toy.h'),
                    '--model_name', 'toy', *extra])

    def summary(self, layer_types, first_inputs=6):
        layers = [{'type': 'Linear', 'inputs': first_inputs, 'outputs': 8}, {'type': layer_types}, {'type': 'Linear', 'inputs': 8, 'outputs': 8},
                  {'type': layer_types}, {'type': 'Linear', 'inputs': 8, 'outputs': 2}, {'type': 'Softmax'}]
        path = os.path.join(self.tmp, f'summary_{layer_types}_{first_inputs}.json')
        json.dump({'layers': layers}, open(path, 'w'))
        return path

    def test_stops_without_knowing_the_activation(self):
        result = self.export()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('does not record its activation function', result.stderr)

    def test_assume_relu_exports_and_the_checks_pass(self):
        result = self.export('--assume_relu', '--check_csv', self.check_csv)
        self.assertEqual(result.returncode, 0, result.stderr[-1500:])
        self.assertIn('header parsed back: identical parameters', result.stdout)
        self.assertIn('scalar transcription of the firmware loop == emulation', result.stdout)
        self.assertIn('layer sizes: [6, 8, 8, 2]', result.stdout)

    def test_relu_summary_passes_even_if_the_first_layer_has_more_inputs(self):
        for first_inputs in (6, 7):                       # the AutoGluon network can take more inputs than the data has columns
            result = self.export('--architecture_json', self.summary('ReLU', first_inputs))
            self.assertEqual(result.returncode, 0, result.stderr[-1500:])

    def test_tanh_summary_stops_the_export(self):
        result = self.export('--architecture_json', self.summary('Tanh'))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Tanh', result.stderr)

    def test_summary_of_another_network_stops_the_export(self):
        path = os.path.join(self.tmp, 'other.json')
        json.dump({'layers': [{'type': 'Linear', 'inputs': 6, 'outputs': 16}, {'type': 'ReLU'}, {'type': 'Linear', 'inputs': 16, 'outputs': 2}]}, open(path, 'w'))
        result = self.export('--architecture_json', path)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('wrong summary for this checkpoint', result.stderr)

    def test_integer_emulation_follows_the_pytorch_model(self):
        import torch
        import export_qat_int8 as ex
        torch.backends.quantized.engine = 'onednn' if 'onednn' in torch.backends.quantized.supported_engines else 'qnnpack'
        model, indices = ex.load_quantized_model(torch.load(self.checkpoint, map_location='cpu', weights_only=False))
        params = ex.extract_parameters(model, indices)
        x = np.random.default_rng(5).random((500, 6)).astype(np.float32)
        with torch.no_grad():
            torch_pred = model(torch.tensor(x)).numpy().argmax(1)
        emulated = ex.emulate(params, x).argmax(1)
        self.assertGreater(np.mean(torch_pred == emulated), 0.98)


class ConversionDiagnosticTests(unittest.TestCase):
    """utils.quantization.compare_fake_quantized_and_int8 (autogluon_to_pytorch_qat.py --diagnose_conversion) on small QAT networks."""

    @staticmethod
    def build(activation, qconfig_name='qnnpack', consistent=False):
        import copy
        import torch
        import torch.nn as nn
        from torch.quantization import DeQuantStub, QuantStub, convert, disable_observer, prepare_qat
        from utils.quantization import consistent_weight_qconfig, set_quantized_engine
        set_quantized_engine('onednn' if 'onednn' in torch.backends.quantized.supported_engines else 'qnnpack')

        class Block(nn.Module):
            def __init__(self, layers):
                super().__init__()
                self.main_block = nn.Sequential(*layers)

            def forward(self, x):
                return self.main_block(x)

        class Wrapper(nn.Module):
            def __init__(self, model):
                super().__init__()
                self.quant, self.model, self.dequant = QuantStub(), model, DeQuantStub()

            def forward(self, x):
                return self.dequant(self.model(self.quant(x)))

        torch.manual_seed(0)
        x = torch.rand(1500, 6)
        y = (x[:, 0] + x[:, 1] > 1.0).long()
        net = Wrapper(Block([nn.Linear(6, 16), activation(), nn.Identity(), nn.Dropout(0.1), nn.Linear(16, 16), activation(), nn.Dropout(0.1),
                             nn.Linear(16, 2)]))
        net.qconfig = torch.quantization.get_default_qat_qconfig(qconfig_name)
        if consistent:
            net.qconfig = consistent_weight_qconfig(net.qconfig)
        prepare_qat(net, inplace=True)
        optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
        for _ in range(120):
            net.train()
            optimizer.zero_grad()
            nn.functional.cross_entropy(net(x), y).backward()
            optimizer.step()
        net.eval()
        fake = copy.deepcopy(net)
        fake.apply(disable_observer)
        if consistent:                      # what autogluon_to_pytorch_qat.py --consistent_weight_quantizer does before convert()
            net.apply(disable_observer)
        loader = [(x[i:i + 256], y[i:i + 256]) for i in range(0, len(x), 256)]
        return fake, convert(net), loader

    def test_faithful_conversion_of_a_relu_network(self):
        from utils.quantization import compare_fake_quantized_and_int8
        fake, int8, loader = self.build(__import__('torch').nn.ReLU)
        report = compare_fake_quantized_and_int8(fake, int8, loader)
        stages = {row['stage']: row for row in report['stages']}
        self.assertEqual(report['rows'], 1500)
        self.assertEqual([row['type'] for row in report['stages']], ['Quantize', 'Linear', 'ReLU', 'Linear', 'ReLU', 'Linear', 'DeQuantize'])
        self.assertFalse(any(row['qparams_differ'] for row in report['stages']))        # a ReLU keeps the grid of the Linear before it
        self.assertLess(stages['quant']['cumulative_max_lsb'], 1e-3)
        self.assertLess(stages['model.main_block.1']['local_max_lsb'], 1e-3)             # a ReLU adds no error of its own
        for name in ('model.main_block.0', 'model.main_block.4', 'model.main_block.7'):
            self.assertLess(stages[name]['local_max_lsb'], 3.0)                         # rounding of one or two steps, no more
            self.assertLess(stages[name]['local_mean_lsb'], 0.5)
            self.assertLess(stages[name]['input_off_grid_max_lsb'], 1e-3)               # both quantize every activation the same way (float noise)
            self.assertLess(stages[name]['bias_over_int32'], 1.0)
            self.assertGreater(stages[name]['requant_scale'], 0.0)
        self.assertGreater(report['decision']['agree'] / report['decision']['rows'], 0.97)

    def test_it_reads_the_models_and_changes_nothing(self):
        import torch
        from utils.quantization import compare_fake_quantized_and_int8
        fake, int8, loader = self.build(torch.nn.ReLU)
        state = {key: value.clone() for key, value in fake.state_dict().items()}
        hooks = [len(module._forward_hooks) for module in fake.modules()] + [len(module._forward_hooks) for module in int8.modules()]
        output = fake(loader[0][0]).clone()
        compare_fake_quantized_and_int8(fake, int8, loader)
        self.assertTrue(all(torch.equal(state[key], value) for key, value in fake.state_dict().items()))
        self.assertEqual(hooks, [len(module._forward_hooks) for module in fake.modules()] + [len(module._forward_hooks) for module in int8.modules()])
        self.assertTrue(torch.equal(output, fake(loader[0][0])))

    def test_it_finds_a_stage_whose_quantization_differs(self):
        import copy
        import torch
        from utils.quantization import compare_fake_quantized_and_int8
        fake, int8, loader = self.build(torch.nn.ReLU)
        baseline = {row['stage']: row for row in compare_fake_quantized_and_int8(fake, int8, loader)['stages']}
        broken = copy.deepcopy(fake)
        broken.model.main_block[0].activation_post_process.activation_post_process.max_val.mul_(4.0)     # a wider range at the output of the first Linear
        report = compare_fake_quantized_and_int8(broken, int8, loader)
        stages = {row['stage']: row for row in report['stages']}
        self.assertTrue(stages['model.main_block.0']['qparams_differ'])
        self.assertFalse(stages['quant']['qparams_differ'])
        self.assertGreater(stages['model.main_block.4']['input_off_grid_mean_lsb'], 0.1)    # the fake network feeds the second Linear another grid
        self.assertGreater(stages['model.main_block.0']['local_mean_lsb'], baseline['model.main_block.0']['local_mean_lsb'] + 0.2)

    def test_tanh_has_the_same_fixed_parameters_in_both_models(self):
        """PyTorch quantizes a Tanh with scale 1/128 and zero point 128 in the fake-quantized and in the INT8 model alike, so the
        INT8 model of a tanh network does not quantize that output differently."""
        import torch
        from utils.quantization import compare_fake_quantized_and_int8
        fake, int8, loader = self.build(torch.nn.Tanh)
        report = compare_fake_quantized_and_int8(fake, int8, loader)
        tanh = [row for row in report['stages'] if row['type'] == 'Tanh']
        self.assertEqual(len(tanh), 2)
        for row in tanh:
            self.assertAlmostEqual(row['int8_scale'], 1 / 128)
            self.assertEqual(row['int8_zero_point'], 128)
            self.assertFalse(row['qparams_differ'])

    def test_report_text_and_csv(self):
        import torch
        from utils.quantization import STAGE_COLUMNS, compare_fake_quantized_and_int8, format_conversion_report, write_conversion_csv
        fake, int8, loader = self.build(torch.nn.ReLU)
        report = compare_fake_quantized_and_int8(fake, int8, loader, max_rows=300)
        self.assertEqual(report['rows'], 300)
        text = '\n'.join(format_conversion_report(report))
        for expected in ('Conversion diagnostic on 300 test rows', 'model.main_block.7', 'Logits: mean margin', 'Decisions: fake-quantized and INT8 agree'):
            self.assertIn(expected, text)
        path = os.path.join(tempfile.mkdtemp(), 'diagnostic.csv')
        write_conversion_csv(report, path)
        table = pd.read_csv(path)
        self.assertEqual(list(table.columns), STAGE_COLUMNS)
        self.assertEqual(len(table), len(report['stages']))

    def test_script_option_is_defined_and_needs_qat(self):
        source = (SCRIPTS / 'autogluon_to_pytorch_qat.py').read_text(encoding='utf-8')
        self.assertIn("'--diagnose_conversion'", source)
        self.assertIn("'--diagnose_rows'", source)
        self.assertIn('if args.diagnose_conversion and not args.qat', source)
        self.assertIn("'--consistent_weight_quantizer'", source)
        self.assertIn('if args.consistent_weight_quantizer and not args.qat', source)
        # the observers are frozen right before the conversion only under the option: the original protocol converts the live model
        self.assertRegex(source, r'if args\.consistent_weight_quantizer:\n(\s*#[^\n]*\n)*\s*qat_model\.apply\(disable_observer\)\n\s*qat_model = convert\(qat_model\)')

    def test_consistent_weight_quantizer_scale_and_weights_match_the_int8_model(self):
        """With the plain FakeQuantize for the weights (and the observers frozen before convert()) the INT8 weights are the fake-quantized ones: same
        scale, same codes. The report prints the ratio of the two scales (the fused default is 0.39 % off in PyTorch 2.1 and may be 1 elsewhere)."""
        import torch
        from utils.quantization import compare_fake_quantized_and_int8
        fake, int8, loader = self.build(torch.nn.ReLU, consistent=True)
        report = compare_fake_quantized_and_int8(fake, int8, loader)
        linear = [row for row in report['stages'] if row['type'] == 'Linear']
        self.assertEqual(len(linear), 3)
        for row in linear:
            self.assertAlmostEqual(row['weight_scale_fake_over_int8'], 1.0, places=6)
            self.assertEqual(row['weight_codes_differ_fraction'], 0.0)
            self.assertLess(row['weight_max_diff_lsb'], 1e-3)
        default_fake, default_int8, _ = self.build(torch.nn.ReLU)
        default = [row for row in compare_fake_quantized_and_int8(default_fake, default_int8, loader)['stages'] if row['type'] == 'Linear']
        for row in default:
            self.assertTrue(0.9 < row['weight_scale_fake_over_int8'] < 1.1)

    def test_consistent_weight_qconfig_keeps_everything_else_of_the_configuration(self):
        import torch
        from torch.ao.quantization import FakeQuantize, QConfig, default_qconfig
        from torch.ao.quantization.fake_quantize import FusedMovingAvgObsFakeQuantize
        from utils.quantization import consistent_weight_qconfig
        for name in ('qnnpack', 'onednn', 'x86', 'fbgemm'):
            base = torch.quantization.get_default_qat_qconfig(name)
            fused = base.weight()
            self.assertIsInstance(fused, FusedMovingAvgObsFakeQuantize)
            changed = consistent_weight_qconfig(base)
            self.assertIsInstance(changed, QConfig)
            self.assertIs(changed.activation, base.activation)                          # activations keep their (consistent) fused quantizer
            plain = changed.weight()
            self.assertIs(type(plain), FakeQuantize)                                     # not the fused kernel
            self.assertIs(type(plain.activation_post_process), type(fused.activation_post_process))
            for attribute in ('dtype', 'qscheme', 'quant_min', 'quant_max', 'ch_axis'):
                self.assertEqual(getattr(plain, attribute), getattr(fused, attribute), f'{name}: {attribute}')
        # a configuration whose weight quantizer is not the fused one is returned as it is (the script reports that the option did nothing)
        self.assertIs(consistent_weight_qconfig(default_qconfig), default_qconfig)

    def test_diagnostic_handles_per_channel_weights(self):
        """The x86 / fbgemm QAT configuration quantizes the weights per output channel: the report must still be produced."""
        import torch
        from utils.quantization import compare_fake_quantized_and_int8, format_conversion_report
        fake, int8, loader = self.build(torch.nn.ReLU, qconfig_name='x86')
        report = compare_fake_quantized_and_int8(fake, int8, loader)
        linear = [row for row in report['stages'] if row['type'] == 'Linear']
        self.assertEqual(len(linear), 3)
        for row in linear:
            self.assertGreater(row['weight_scale_int8'], 0.0)
            self.assertTrue(0.9 < row['weight_scale_fake_over_int8'] < 1.1)
            self.assertLess(row['weight_max_diff_lsb'], 2.0)
        self.assertIn('fake/INT8', '\n'.join(format_conversion_report(report)))


class QuantizationAblationTests(unittest.TestCase):
    """The helpers of quantization_ablation.py apply, in float, one part of what the converted INT8 model does to an FP32 network."""

    @staticmethod
    def small_network():
        import torch
        import torch.nn as nn
        torch.manual_seed(0)

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.main_block = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Dropout(0.1), nn.Linear(16, 2))

            def forward(self, x):
                return self.main_block(x)

        class Wrapper(nn.Module):
            def __init__(self, model):
                super().__init__()
                self.quant, self.model, self.dequant = torch.quantization.QuantStub(), model, torch.quantization.DeQuantStub()

            def forward(self, x):
                return self.dequant(self.model(self.quant(x)))
        return Block(), Wrapper

    def test_uint8_grid_matches_pytorchs_observer(self):
        import torch
        from torch.ao.quantization import MinMaxObserver
        from utils.quantization import uint8_grid_from_range
        for low, high in ((0.0, 1.0), (-0.2921928, 158.0378), (-1.0, 1.0), (2.0, 5.0), (-5.0, -1.0)):
            observer = MinMaxObserver(dtype=torch.quint8, qscheme=torch.per_tensor_affine)
            observer(torch.tensor([low, high]))
            scale, zero_point = observer.calculate_qparams()
            mine = uint8_grid_from_range(low, high)
            self.assertAlmostEqual(mine[0], float(scale), places=6)
            self.assertEqual(mine[1], int(zero_point))

    def test_rounding_to_the_grid_is_what_the_quantize_op_does(self):
        import torch
        from utils.quantization import round_to_uint8_grid
        torch.manual_seed(0)
        x = torch.rand(500, 8) * 3 - 0.5                      # part of it falls outside the range and is clamped
        scale, zero_point = 0.0123, 40
        mine = round_to_uint8_grid(x, scale, zero_point)
        real = torch.dequantize(torch.quantize_per_tensor(x, scale, zero_point, torch.quint8))
        self.assertLessEqual(float((mine - real).abs().max()), scale * 1.001)            # at most a tie rounded the other way
        self.assertLess(float((mine != real).float().mean()), 0.001)
        self.assertLessEqual(float(mine.max()), (255 - zero_point) * scale + 1e-6)         # clamped at the top of the range
        self.assertGreaterEqual(float(mine.min()), -zero_point * scale - 1e-6)

    def test_int8_weights_are_those_of_the_post_training_conversion(self):
        import copy
        import torch
        import torch.quantization as tq
        from utils.quantization import set_quantized_engine, with_int8_weights
        set_quantized_engine('onednn' if 'onednn' in torch.backends.quantized.supported_engines else 'qnnpack')
        network, Wrapper = self.small_network()
        before = copy.deepcopy(network.state_dict())
        rounded = with_int8_weights(network)
        self.assertTrue(all(torch.equal(before[key], value) for key, value in network.state_dict().items()))     # the model itself is not touched
        wrapped = Wrapper(copy.deepcopy(network))
        wrapped.eval()
        wrapped.qconfig = tq.get_default_qconfig('qnnpack')
        tq.prepare(wrapped, inplace=True)
        wrapped(torch.rand(64, 6))
        tq.convert(wrapped, inplace=True)
        for index in (0, 3):
            converted = wrapped.model.main_block[index].weight().dequantize()
            self.assertTrue(torch.allclose(converted, rounded.main_block[index].weight, atol=1e-6))
            self.assertTrue(torch.equal(network.main_block[index].bias, rounded.main_block[index].bias))        # biases stay in float
            self.assertFalse(torch.equal(network.main_block[index].weight, rounded.main_block[index].weight))   # and the weights did change

    def test_read_input_grid_from_a_converted_checkpoint(self):
        import copy
        import torch
        import torch.quantization as tq
        from utils.quantization import read_input_grid, set_quantized_engine
        set_quantized_engine('onednn' if 'onednn' in torch.backends.quantized.supported_engines else 'qnnpack')
        network, Wrapper = self.small_network()
        wrapped = Wrapper(copy.deepcopy(network))
        wrapped.eval()
        wrapped.qconfig = tq.get_default_qconfig('qnnpack')
        tq.prepare(wrapped, inplace=True)
        wrapped(torch.rand(64, 6) * 4 - 1)
        tq.convert(wrapped, inplace=True)
        folder = tempfile.mkdtemp()
        path = os.path.join(folder, 'qat_pytorch_model_exp1.pth')
        torch.save(wrapped.state_dict(), path)
        scale, zero_point = read_input_grid(path)
        self.assertAlmostEqual(scale, float(wrapped.quant.scale), places=7)
        self.assertEqual(zero_point, int(wrapped.quant.zero_point))
        self.assertIsNone(read_input_grid(os.path.join(folder, 'missing.pth')))
        other = os.path.join(folder, 'other.pth')
        torch.save({'something': torch.zeros(1)}, other)
        self.assertIsNone(read_input_grid(other))

    def test_logged_accuracies_and_script_options(self):
        sys.path.insert(0, str(SCRIPTS))
        source = (SCRIPTS / 'quantization_ablation.py').read_text(encoding='utf-8')
        for option in ("'--predictor_path'", "'--data_dir_template'", "'--models_dir'", "'--experiments'", "'--seeds'", "'--output_csv'"):
            self.assertIn(option, source)
        self.assertIn('experiment == 5', source)                 # Experiment 5 prunes features: not evaluated here
        log = ('Accuracy of the normal model on the test dataset: 95.12%\nSize (KB): 1\nAccuracy of the QAT model before conversion (fake quantization) '
               'on the test dataset: 80.50%\nAccuracy of the QAT model on the test dataset: 80.25%\n')
        folder = tempfile.mkdtemp()
        with open(os.path.join(folder, 'execution_log_exp100600.txt'), 'w', encoding='utf-8') as handle:
            handle.write(log)
        # the function lives in a script that imports AutoGluon: evaluate only its source here
        namespace = {'os': os, 're': __import__('re')}
        start = source.index('def logged_accuracies')
        exec(source[start:source.index('def main')], namespace)
        self.assertEqual(namespace['logged_accuracies'](folder, 100600), (95.12, 80.50, 80.25))
        self.assertEqual(namespace['logged_accuracies'](folder, 100601), (None, None, None))


def functions_of(script, *names, **namespace):
    """The named functions of a script that imports AutoGluon, compiled from its source without importing it; `namespace` gives them their globals."""
    tree = ast.parse((SCRIPTS / script).read_text(encoding='utf-8'))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert sorted(node.name for node in nodes) == sorted(names), names
    exec(compile(ast.Module(body=nodes, type_ignores=[]), script, 'exec'), namespace)
    return [namespace[name] for name in names]


class QatValidationTests(unittest.TestCase):
    """The validation pass of the training loop must leave the QAT model as it is: its observers keep updating in eval() mode unless they are frozen."""

    @staticmethod
    def build(consistent):
        import torch
        import torch.nn as nn
        from torch.quantization import DeQuantStub, QuantStub, get_default_qat_qconfig, prepare_qat
        from utils.quantization import consistent_weight_qconfig

        class Wrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.quant, self.dequant = QuantStub(), DeQuantStub()
                self.model = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 2))

            def forward(self, x):
                return self.dequant(self.model(self.quant(x)))

        torch.manual_seed(0)
        net = Wrapper()
        qconfig = get_default_qat_qconfig('qnnpack')
        net.qconfig = consistent_weight_qconfig(qconfig) if consistent else qconfig
        prepare_qat(net, inplace=True)
        net(torch.rand(256, 6))                                          # one training batch: the observers hold the ranges of data in [0, 1]
        return net

    @staticmethod
    def loaders():
        """A training loader with inputs in [0, 1] and a validation loader with a wider range, which an enabled observer cannot miss."""
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        x = torch.rand(1024, 6, generator=torch.Generator().manual_seed(1))
        y = (x[:, 0] + x[:, 1] > 1.0).long()
        return DataLoader(TensorDataset(x, y), batch_size=128), DataLoader(TensorDataset(1.5 * x - 0.25, y), batch_size=128)

    def training_functions(self):
        import copy
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from utils.quantization import frozen_observers
        return functions_of('autogluon_to_pytorch_qat.py', 'train_pytorch_model', 'validate_pytorch_model', torch=torch, nn=nn, optim=optim,
                            copy=copy, tqdm=lambda iterable, **kwargs: iterable, frozen_observers=frozen_observers)

    def test_validating_does_not_change_the_model(self):
        import torch
        _, validate = self.training_functions()
        _, validation = self.loaders()
        for consistent in (False, True):
            with self.subTest(consistent_weight_quantizer=consistent):
                net = self.build(consistent)
                before = {key: value.clone() for key, value in net.state_dict().items()}
                validate(net, validation, torch.device('cpu'))
                after = net.state_dict()
                self.assertEqual([key for key in before if not torch.equal(before[key], after[key])], [])      # ranges, scales and observer switches
                net.eval()                                                  # the test can fail: eval() alone lets the same rows move the observers
                with torch.no_grad():
                    for inputs, _ in validation:
                        net(inputs)
                self.assertTrue(any(not torch.equal(before[key], value) for key, value in net.state_dict().items()))

    def test_the_restored_checkpoint_scores_what_the_training_logged(self):
        import contextlib
        import copy
        import io
        import re
        import torch
        train_loop, validate = self.training_functions()
        train, validation = self.loaders()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            net = train_loop(self.build(consistent=True), train, validation, 4, torch.device('cpu'))
        logged = float(re.search(r'Restored best checkpoint \(val_accuracy=([0-9.]+)\)', output.getvalue()).group(1))
        probe = copy.deepcopy(net)
        probe.apply(torch.ao.quantization.disable_observer)
        self.assertAlmostEqual(validate(probe, validation, torch.device('cpu'))[1], logged, delta=5e-5)


class ConsistentRunWiringTests(unittest.TestCase):
    """--consistent-weight-quantizer / --diagnose-conversion through cluster/submit_experiments.sh and run_multiseed.py: the original protocol's
    commands do not change, and a run with the new quantizer cannot be written over the original protocol's folder."""

    def flags(self, experiment=7):
        from utils.experiments import experiment_flags
        return experiment_flags(experiment)

    def test_flags_are_added_once_and_in_order(self):
        from run_multiseed import add_optional_flags
        base = self.flags()
        self.assertEqual(add_optional_flags(base, 'x/compressed_models_qatfp32'), base)                        # nothing asked: nothing changes
        self.assertEqual(add_optional_flags(base, 'x/compressed_models_qatfp32', keep_batchnorm=True), base + ' --keep_batchnorm')
        full = add_optional_flags(base, 'x/compressed_models_consistent/', True, True, True)                   # a trailing slash is fine
        self.assertEqual(full, base + ' --keep_batchnorm --consistent_weight_quantizer --diagnose_conversion')
        self.assertEqual(add_optional_flags(full, 'x/compressed_models_consistent', True, True, True), full)    # never twice

    def test_the_new_quantizer_cannot_go_to_another_folder_or_without_qat(self):
        from run_multiseed import add_optional_flags
        base = self.flags()
        for folder in ('x/compressed_models_qatfp32', 'x/compressed_models', 'x/compressed_models_bnfold'):
            with self.assertRaises(ValueError, msg=folder):
                add_optional_flags(base, folder, consistent_weight_quantizer=True)
        with self.assertRaises(ValueError):                                                                        # also when the flag comes in --extra_args
            add_optional_flags(base + ' --consistent_weight_quantizer', 'x/compressed_models_qatfp32')
        for flag in ('consistent_weight_quantizer', 'diagnose_conversion'):
            with self.assertRaises(ValueError):
                add_optional_flags('--normal', 'x/compressed_models_consistent', **{flag: True})                 # no --qat: nothing to act on

    def test_run_multiseed_lists_the_new_options(self):
        result = subprocess.run([sys.executable, str(SCRIPTS / 'run_multiseed.py'), '--help'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr[-500:])
        self.assertIn('--consistent_weight_quantizer', result.stdout)
        self.assertIn('--diagnose_conversion', result.stdout)

    @unittest.skipUnless(shutil.which('bash'), 'bash is not available')
    def test_submit_script_dry_run(self):
        script = 'cluster/submit_experiments.sh'
        check = subprocess.run(['bash', '-n', script], cwd=ROOT, capture_output=True, text=True)
        if check.returncode != 0:
            self.skipTest(f'this bash cannot read the script: {check.stderr[-200:]}')

        def dry(*options):
            result = subprocess.run(['bash', script, 'TON_IoT', *options, '--dry-run'], cwd=ROOT, capture_output=True, text=True,
                                    env=dict(os.environ, PROJECT_DIR='/p/automl_nids'))
            return result.returncode, result.stdout + result.stderr

        code, text = dry('--keep-batchnorm', '--consistent-weight-quantizer', '--diagnose-conversion', '--run-name', 'consistent', '--experiments', '7')
        self.assertEqual(code, 0, text[-400:])
        self.assertIn('--job-name=ton-consistent-exp7', text)
        self.assertIn('--experiment 7 --keep_batchnorm --consistent_weight_quantizer --diagnose_conversion', text)
        self.assertIn('/compressed_models_consistent', text)
        code, text = dry('--keep-batchnorm', '--consistent-weight-quantizer', '--experiments', '7')                 # no --run-name: stops
        self.assertNotEqual(code, 0)
        self.assertIn('--run-name', text)
        code, text = dry('--keep-batchnorm', '--consistent-weight-quantizer', '--run-name', 'qatfp32', '--experiments', '7')   # the original folder: stops
        self.assertNotEqual(code, 0)
        code, text = dry('--keep-batchnorm', '--run-name', 'qatfp32', '--experiments', '7')                          # the original protocol: command as before
        self.assertEqual(code, 0, text[-400:])
        self.assertIn('/compressed_models_qatfp32', text)
        self.assertNotIn('consistent', text)
        self.assertNotIn('--diagnose_conversion', text)


def execution_log(normal_validation, normal_test, qat_validation, qat_test, with_validation=True):
    """The parts of an execution_log_exp<N>.txt that parse_log_file() reads (format written by autogluon_to_pytorch_qat.py: it prints the validation
    accuracy as a fraction; every argument of this function is in %)."""
    restored = (lambda value: f'Restored best checkpoint (val_accuracy={value / 100:.4f})\n') if with_validation else (lambda value: '')
    return ('Training Normal PyTorch Model:\nEpoch [1/3], Loss: 0.4000\nValidation Loss: 0.3, Validation Accuracy: 0.9000\n' + restored(normal_validation) +
            f'Accuracy of the normal model on the test dataset: {normal_test:.2f}%\nSize (KB): 12.50\n'
            'Training QAT PyTorch Model:\nEpoch [1/3], Loss: 0.3000\nValidation Loss: 0.2, Validation Accuracy: 0.9100\n' + restored(qat_validation) +
            f'Accuracy of the QAT model on the test dataset: {qat_test:.2f}%\nSize (KB): 3.10\n')


class ValidationAndRescalingTests(unittest.TestCase):
    """The validation accuracy is stored next to the test accuracy, and the near-zero rescaling is one vectorized function."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.root = os.path.join(cls.tmp, 'DS', 'balanced_binary')
        cls.models = os.path.join(cls.root, 'compressed_models')
        os.makedirs(cls.models)
        # experiment -> (FP32 validation, FP32 test, QAT validation, QAT test) of seeds 0 and 1; experiment 4 is better on validation, experiment 3 on test
        values = {3: [(98.0, 97.0, 97.5, 96.5), (98.2, 97.2, 97.7, 96.7)], 4: [(99.0, 96.0, 98.5, 95.5), (99.2, 96.2, 98.7, 95.7)]}
        for experiment, seeds in values.items():
            rows = []
            for seed, (normal_validation, normal_test, qat_validation, qat_test) in enumerate(seeds):
                number = 100000 + experiment * 100 + seed
                with open(os.path.join(cls.models, f'execution_log_exp{number}.txt'), 'w') as handle:
                    handle.write(execution_log(normal_validation, normal_test, qat_validation, qat_test))
                rows.append({'seed': seed, 'normal_test_accuracy': normal_test, 'qat_test_accuracy': qat_test, 'qat_fake_accuracy': qat_test + 0.1})
            pd.DataFrame(rows).to_csv(os.path.join(cls.models, f'multiseed_exp{experiment}_results.csv'), index=False)       # a CSV that predates the new columns

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_log_parser_reads_the_validation_accuracy_of_both_trainings_in_percent(self):
        from utils.log_parsing import parse_log_file
        path = os.path.join(self.tmp, 'log.txt')
        with open(path, 'w') as handle:
            handle.write(execution_log(98.67, 98.64, 98.12, 98.42))
        parsed = parse_log_file(path)
        self.assertAlmostEqual(parsed['normal_val_accuracy'], 98.67, places=6)
        self.assertAlmostEqual(parsed['qat_val_accuracy'], 98.12, places=6)
        self.assertAlmostEqual(parsed['qat_test_accuracy'], 98.42)           # the numbers it already parsed are unchanged

    def test_log_parser_leaves_none_when_the_log_predates_the_line(self):
        from utils.log_parsing import parse_log_file
        path = os.path.join(self.tmp, 'old_log.txt')
        with open(path, 'w') as handle:
            handle.write(execution_log(0, 98.64, 0, 98.42, with_validation=False))
        parsed = parse_log_file(path)
        self.assertIsNone(parsed['normal_val_accuracy'])
        self.assertIsNone(parsed['qat_val_accuracy'])
        self.assertAlmostEqual(parsed['normal_test_accuracy'], 98.64)

    def test_validation_is_recovered_from_the_logs_when_the_csv_has_no_columns(self):
        import contextlib
        import io
        from utils.results import load_multiseed, with_validation
        runs = load_multiseed(self.root, 'compressed_models', 3)
        self.assertNotIn('normal_val_accuracy', runs)
        filled = with_validation(runs, self.root, 'compressed_models', 3)
        self.assertEqual(list(filled['normal_val_accuracy']), [98.0, 98.2])
        self.assertEqual(list(filled['qat_val_accuracy']), [97.5, 97.7])
        # a CSV that already has the columns keeps its own values (the logs are not read)
        runs['normal_val_accuracy'] = [50.0, 60.0]
        runs['qat_val_accuracy'] = [51.0, 61.0]
        self.assertEqual(list(with_validation(runs, self.root, 'compressed_models', 3)['normal_val_accuracy']), [50.0, 60.0])
        # a missing log gives NaN and a warning, not an exception
        os.remove(os.path.join(self.models, 'execution_log_exp100301.txt'))
        try:
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                partial = with_validation(load_multiseed(self.root, 'compressed_models', 3), self.root, 'compressed_models', 3)
            self.assertEqual(partial['normal_val_accuracy'].iloc[0], 98.0)
            self.assertTrue(np.isnan(partial['normal_val_accuracy'].iloc[1]))
            self.assertIn('WARNING', printed.getvalue())
        finally:
            with open(os.path.join(self.models, 'execution_log_exp100301.txt'), 'w') as handle:
                handle.write(execution_log(98.2, 97.2, 97.7, 96.7))

    def test_validation_table_shows_both_accuracies_and_both_rankings(self):
        out = os.path.join(self.tmp, 'validation_out')
        result = run([sys.executable, SCRIPTS / 'build_validation_test_table.py', '--dataset', f'DS={self.root}', '--experiments', '3', '4', '--output_dir', out])
        self.assertEqual(result.returncode, 0, result.stderr[-1500:])
        table = pd.read_csv(os.path.join(out, 'validation_test_table.csv')).set_index('experiment')
        self.assertAlmostEqual(table.loc[3, 'fp32_val_mean'], 98.1)
        self.assertAlmostEqual(table.loc[3, 'fp32_test_mean'], 97.1)
        self.assertAlmostEqual(table.loc[4, 'qat_val_mean'], 98.6)
        self.assertAlmostEqual(table.loc[4, 'int8_test_mean'], 95.6)
        text = pathlib.Path(out, 'validation_test_table.md').read_text(encoding='utf-8')
        self.assertIn('Exp. 4 > Exp. 3', text)                       # by validation
        self.assertIn('Exp. 3 > Exp. 4', text)                       # by test
        self.assertIn('no (Exp. 4 by validation, Exp. 3 by test)', text)

    def test_rescale_near_zero_is_the_per_cell_rule_it_replaces(self):
        from utils.preprocessing import NEAR_ZERO_THRESHOLD, rescale_near_zero
        factor = 1e6
        edge = [0.0, -0.0, 1e-7, -1e-7, 9.99999e-7, 1e-6, -1e-6, 1.000001e-6, 5e-324, 0.5, 1.0, -3.2, 1e12, np.nan, np.inf, -np.inf]
        rng = np.random.default_rng(0)
        frame = pd.DataFrame({'a': edge, 'b': rng.choice(edge, len(edge)), 'c': rng.lognormal(-14, 3, len(edge)) * rng.choice([-1, 1], len(edge)),
                              'n': np.arange(len(edge)) % 3})                                 # an integer column: its zeros are rescaled to 0.0 and cast back
        original_rule = lambda x: x * factor if abs(x) < NEAR_ZERO_THRESHOLD else x
        cell_by_cell = frame.map(original_rule) if hasattr(frame, 'map') else frame.applymap(original_rule)
        vectorized = rescale_near_zero(frame, factor)
        self.assertEqual(list(vectorized.columns), list(frame.columns))
        for column in frame.columns:
            np.testing.assert_array_equal(vectorized[column].to_numpy(), cell_by_cell[column].to_numpy(), err_msg=column)
            self.assertEqual(vectorized[column].astype(frame[column].dtype).dtype, frame[column].dtype)
        np.testing.assert_array_equal(vectorized['n'].astype(frame['n'].dtype).to_numpy(), frame['n'].to_numpy())     # integer zeros stay zeros
        array = frame[['a', 'b', 'c']].to_numpy()
        np.testing.assert_array_equal(rescale_near_zero(array, factor), np.where(np.abs(array) < 1e-6, array * factor, array))       # array path = the old expression
        self.assertEqual(rescale_near_zero(array, factor).dtype, np.float64)

    def test_the_scripts_use_the_shared_rescaling_and_the_dead_option_is_gone(self):
        for name in ('autogluon_to_pytorch_qat.py', 'evaluate_checkpoint_metrics.py', 'per_family_recall.py', 'robustness_noise_eval.py',
                     'verify_functional_equivalence.py', 'input_resolution_diagnostic.py'):
            text = (SCRIPTS / name).read_text(encoding='utf-8')
            self.assertIn('rescale_near_zero', text, name)
            self.assertNotIn('applymap', text, name)
            self.assertNotIn('< 1e-6', text, name)                       # the threshold is NEAR_ZERO_THRESHOLD, defined once
            self.assertNotIn('>= 1e-6', text, name)
        self.assertNotIn('modify_test', (SCRIPTS / 'autogluon_to_pytorch_qat.py').read_text(encoding='utf-8'))
        for name in ('load_model_from_predictor', 'deep_get_size', 'CDataJSONEncoder'):
            self.assertNotIn(name, (SCRIPTS / 'utils' / 'common.py').read_text(encoding='utf-8'))


class NothingIsOverwrittenTests(unittest.TestCase):
    """A repetition into a folder that already holds a run stops before writing anything (autogluon_to_pytorch_qat.py and run_multiseed.py)."""

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.folder, ignore_errors=True)

    def write(self, name, text='kept'):
        with open(os.path.join(self.folder, name), 'w', encoding='utf-8') as handle:
            handle.write(text)

    def contents(self):
        return {name: (pathlib.Path(self.folder) / name).read_text(encoding='utf-8') for name in sorted(os.listdir(self.folder))}

    def test_the_files_of_a_run_are_found_by_its_number(self):
        from utils.experiments import existing_run_files
        self.assertEqual(existing_run_files(self.folder, 100300), [])
        self.assertEqual(existing_run_files(os.path.join(self.folder, 'missing'), 100300), [])
        for name in ('qat_pytorch_model_exp100300.pth', 'execution_log_exp100300.txt', 'execution_log_exp100301.txt', 'execution_log_exp1003000.txt'):
            self.write(name)
        self.assertEqual(existing_run_files(self.folder, 100300), ['execution_log_exp100300.txt', 'qat_pytorch_model_exp100300.pth'])
        self.assertEqual(existing_run_files(self.folder, 100302), [])

    @unittest.skipUnless(importlib.util.find_spec('autogluon'), 'the training script imports AutoGluon')
    def test_the_training_script_does_not_empty_an_existing_log(self):
        self.write('execution_log_exp100300.txt', 'the log of the first run')
        result = run([sys.executable, SCRIPTS / 'autogluon_to_pytorch_qat.py', '--predictor_path', 'nowhere', '--data_dir', 'nowhere',
                      '--output_dir', self.folder, '--experiment_number', '100300', '--normal'])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('nothing is overwritten', result.stderr)
        self.assertEqual(self.contents(), {'execution_log_exp100300.txt': 'the log of the first run'})

    def test_ptq_does_not_replace_a_saved_model(self):
        self.write('ptq_pytorch_model_exp200300.pth', 'the model of the first run')
        result = run([sys.executable, SCRIPTS / 'post_training_quantization.py', '--predictor_path', 'nowhere', '--data_dir', 'nowhere',
                      '--output_dir', self.folder, '--experiment_number', '200300'])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('nothing is overwritten', result.stderr)
        self.assertEqual(self.contents(), {'ptq_pytorch_model_exp200300.pth': 'the model of the first run'})

    def test_run_multiseed_checks_every_seed_and_the_results_table_before_starting(self):
        for existing in ('normal_pytorch_model_exp100303.pth', 'multiseed_exp3_results.csv'):         # the last seed, and the table of the experiment
            with self.subTest(existing=existing):
                self.write(existing)
                result = run([sys.executable, SCRIPTS / 'run_multiseed.py', '--experiment', '3', '--predictor_path', 'nowhere', '--data_dir', 'nowhere',
                              '--output_dir', self.folder, '--seeds', '0', '1', '2', '3'])
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('nothing is overwritten', result.stderr)
                self.assertNotIn('=== Seed', result.stdout)                                          # no run was started
                self.assertEqual(self.contents(), {existing: 'kept'})
                os.remove(os.path.join(self.folder, existing))


class FloatFirstLayerTests(unittest.TestCase):
    """--float_first_layer: the first Linear runs in float32 and the input is not quantized; the rest of the network is converted to INT8 as usual."""

    @staticmethod
    def network():
        """The layout of the replica (main_block, a BatchNorm replaced by an Identity before the first Linear); the first neuron reads 1000 * x0."""
        import torch
        import torch.nn as nn

        class Base(nn.Module):
            def __init__(self):
                super().__init__()
                self.main_block = nn.Sequential(nn.Identity(), nn.Linear(6, 8), nn.ReLU(), nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 2))

            def forward(self, x):
                return self.main_block(x)

        torch.manual_seed(0)
        base = Base()
        with torch.no_grad():
            base.main_block[1].weight[0] = 0
            base.main_block[1].weight[0, 0] = 1000.0
            base.main_block[1].bias[0] = 0
        return base

    def quantized(self, float_first):
        import torch
        import torch.nn as nn
        from torch.quantization import DeQuantStub, QuantStub, convert, get_default_qat_qconfig, prepare_qat
        from utils.quantization import FloatFirstLayerWrapper

        class Standard(nn.Module):
            def __init__(self, model):
                super().__init__()
                self.quant, self.model, self.dequant = QuantStub(), model, DeQuantStub()

            def forward(self, x):
                return self.dequant(self.model(self.quant(x)))

        net = FloatFirstLayerWrapper(self.network()) if float_first else Standard(self.network())
        net.qconfig = get_default_qat_qconfig('qnnpack')
        if float_first:
            net.keep_first_layer_float()
        prepare_qat(net, inplace=True)
        calibration = torch.rand(512, 6, generator=torch.Generator().manual_seed(1))
        calibration[:, 0] *= 0.002                                      # a heavy-tailed feature: its bulk is far below one input step
        net(calibration)
        fake = copy.deepcopy(net)
        return fake, convert(net.eval())

    def test_the_first_layer_stays_float_and_the_rest_is_int8(self):
        import torch
        import torch.nn as nn
        fake, int8 = self.quantized(float_first=True)
        self.assertEqual(fake.float_layers, 3)
        for module in list(fake.model.main_block)[:3]:
            self.assertFalse(hasattr(module, 'activation_post_process'))
            self.assertFalse(hasattr(module, 'weight_fake_quant'))
        self.assertTrue(hasattr(fake.model.main_block[3], 'weight_fake_quant'))
        self.assertIs(type(int8.model.main_block[1]), nn.Linear)
        self.assertEqual(int8.model.main_block[1].weight.dtype, torch.float32)
        self.assertEqual(int8.model.main_block[3].weight().dtype, torch.qint8)

    def test_values_below_an_input_step_reach_the_quantized_layers(self):
        import torch
        rows = torch.full((2, 6), 0.5)
        rows[:, 0] = torch.tensor([0.0, 0.001])                         # both are input code 0 when the input is quantized in steps of 1/255
        for float_first, distinct in ((False, False), (True, True)):
            _, int8 = self.quantized(float_first)
            seen = []
            handle = int8.quant.register_forward_hook(lambda module, inputs, output: seen.append(output.int_repr().clone()))
            with torch.no_grad():
                int8(rows)
            handle.remove()
            self.assertEqual(bool((seen[0][0] != seen[0][1]).any()), distinct, float_first)

    def test_the_checkpoint_is_recognised_loaded_and_refused_by_the_exporter(self):
        import torch
        import torch.nn as nn
        from torch.quantization import DeQuantStub, QuantStub
        import export_qat_int8 as ex
        from utils.quantization import FloatFirstLayerWrapper, is_float_first_layer

        class Standard(nn.Module):
            def __init__(self, model):
                super().__init__()
                self.quant, self.model, self.dequant = QuantStub(), model, DeQuantStub()

            def forward(self, x):
                return self.dequant(self.model(self.quant(x)))

        _, int8 = self.quantized(float_first=True)
        _, plain = self.quantized(float_first=False)
        block = self.network().main_block
        self.assertTrue(is_float_first_layer(int8.state_dict(), block))
        self.assertFalse(is_float_first_layer(plain.state_dict(), block))
        load, = functions_of('build_tradeoff_table.py', 'try_load_checkpoint', os=os, torch=torch, QATWrapper=Standard,
                             FloatFirstLayerWrapper=FloatFirstLayerWrapper, is_float_first_layer=is_float_first_layer,
                             AutoReplicatedNN=lambda architecture, size: self.network())
        rows = torch.rand(64, 6, generator=torch.Generator().manual_seed(2))
        for model in (int8, plain):
            path = os.path.join(tempfile.mkdtemp(), 'qat.pth')
            torch.save(model.state_dict(), path)
            with torch.no_grad():
                self.assertTrue(torch.equal(load(path, 'qat', None, 6)(rows), model(rows)))
        with self.assertRaisesRegex(ValueError, 'float32'):
            ex.load_quantized_model(int8.state_dict())


class HistogramObserverTests(unittest.TestCase):
    """--activation_observer histogram: HistogramObserver on the input and the activations, the weight quantizer unchanged, still frozen while validating."""

    @staticmethod
    def build(histogram):
        import torch
        import torch.nn as nn
        from torch.quantization import DeQuantStub, QuantStub, get_default_qat_qconfig, prepare_qat
        from utils.quantization import consistent_weight_qconfig, histogram_activation_qconfig

        class Wrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.quant, self.dequant = QuantStub(), DeQuantStub()
                self.model = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Linear(16, 2))

            def forward(self, x):
                return self.dequant(self.model(self.quant(x)))

        torch.manual_seed(0)
        net = Wrapper()
        net.qconfig = consistent_weight_qconfig(get_default_qat_qconfig('qnnpack'))
        if histogram:
            net.qconfig = histogram_activation_qconfig(net.qconfig)
        prepare_qat(net, inplace=True)
        net(torch.rand(256, 6, generator=torch.Generator().manual_seed(1)))
        return net

    def test_activations_use_the_histogram_observer_and_the_weights_do_not_change(self):
        from torch.ao.quantization import HistogramObserver
        net, reference = self.build(histogram=True), self.build(histogram=False)
        for module in (net.quant, net.model[0], net.model[2]):
            self.assertIsInstance(module.activation_post_process.activation_post_process, HistogramObserver)
        self.assertEqual((net.quant.activation_post_process.quant_min, net.quant.activation_post_process.quant_max), (0, 255))
        self.assertEqual(type(net.model[0].weight_fake_quant), type(reference.model[0].weight_fake_quant))
        self.assertEqual(type(net.model[0].weight_fake_quant.activation_post_process),
                         type(reference.model[0].weight_fake_quant.activation_post_process))

    def test_validating_does_not_move_the_histogram_observers(self):
        import copy
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from utils.quantization import frozen_observers
        validate, = functions_of('autogluon_to_pytorch_qat.py', 'validate_pytorch_model', torch=torch, nn=nn, optim=optim, copy=copy,
                                 frozen_observers=frozen_observers)
        net = self.build(histogram=True)
        before = {key: value.clone() for key, value in net.state_dict().items()}
        rows = 3 * torch.rand(512, 6) - 1                                   # outside the range seen in training
        validate(net, [(rows, torch.zeros(512, dtype=torch.long))], torch.device('cpu'))
        after = net.state_dict()
        self.assertEqual([key for key in before if not torch.equal(before[key], after[key])], [])

    def test_the_converted_model_loads_in_the_standard_rebuild(self):
        import torch
        from torch.quantization import convert, get_default_qat_qconfig, prepare_qat
        net = self.build(histogram=True)
        int8 = convert(net.eval())
        rebuilt = self.build(histogram=False)
        rebuilt = convert(rebuilt.eval())
        rebuilt.load_state_dict(int8.state_dict())                          # try_load_checkpoint uses the default observers: same state dict
        rows = torch.rand(64, 6)
        with torch.no_grad():
            self.assertTrue(torch.equal(rebuilt(rows), int8(rows)))


class PercentileClippingTests(unittest.TestCase):
    """--preprocess pclip99: one scale per feature taken from the training split only, values above it clipped to 1."""

    @staticmethod
    def frames():
        rng = np.random.default_rng(0)
        parts = []
        for rows, top in ((2000, 1.0), (500, 3.0)):          # the second part reaches further than the training one
            frame = pd.DataFrame({'ID': range(rows), 'heavy': top * rng.lognormal(0, 2, rows) / 100,
                                  'sparse': np.where(rng.random(rows) < 0.995, 0.0, 0.7), 'Label': rng.integers(0, 2, rows)})
            frame['heavy'] = frame['heavy'].clip(0, 1)
            parts.append(frame)
        return parts

    def test_the_scale_is_the_training_percentile(self):
        from utils.preprocessing import apply_preprocessing
        train, other = self.frames()
        original = train.copy()
        out_train, out_test, out_validation = apply_preprocessing(train, other, other, 'pclip99')
        top = np.percentile(train['heavy'], 99.0)
        self.assertLess(top, 1.0)
        np.testing.assert_allclose(out_train['heavy'], np.minimum(train['heavy'] / top, 1.0))
        np.testing.assert_allclose(out_test['heavy'], np.minimum(other['heavy'] / top, 1.0))          # not the percentile of these rows
        np.testing.assert_allclose(out_validation['heavy'], out_test['heavy'])
        self.assertEqual(out_test['heavy'].max(), 1.0)
        np.testing.assert_allclose(out_train['sparse'], train['sparse'])                              # its 99th percentile is 0: left as it is
        pd.testing.assert_frame_equal(out_train[['ID', 'Label']], train[['ID', 'Label']])
        pd.testing.assert_frame_equal(train, original)                                                # the input frames are not modified

    def test_the_per_family_script_uses_the_training_statistics(self):
        from utils.preprocessing import apply_preprocessing, rescale_near_zero
        train, other = self.frames()
        folder = tempfile.mkdtemp()
        train.to_csv(os.path.join(folder, 'train.csv'), index=False)
        other.to_csv(os.path.join(folder, 'test.csv'), index=False)
        pd.DataFrame({'ID': other['ID'], 'AttackType': np.where(other['Label'] == 1, 'DoS', 'Normal')}).to_csv(
            os.path.join(folder, 'test_attack_types.csv'), index=False)
        load, = functions_of('per_family_recall.py', 'load_test_inputs', os=os, np=np, pd=pd, sys=sys, FEATURE_EXCLUDED=('ID', 'Label'),
                             rescale_near_zero=rescale_near_zero, apply_preprocessing=apply_preprocessing)
        recipe = {'rescale': False, 'preprocess': 'pclip99', 'select': False}
        features, _, _ = load(folder, recipe, 1e6, None)
        expected = apply_preprocessing(train, other, other, 'pclip99')[1][['heavy', 'sparse']].to_numpy(dtype=np.float32)
        np.testing.assert_allclose(features, expected, rtol=1e-6)


class AnalysisSeedTests(unittest.TestCase):
    """run_analyses.py: noise and sweep for several seeds, the single-seed commands as before, and no stage log overwritten."""

    def call(self, *flags, root=None):
        """(data root, [(command after the python executable, log path relative to the root)], exit code) without running anything."""
        import contextlib
        import io
        import run_analyses as ra
        root = root or tempfile.mkdtemp()
        commands, code = [], 0
        original_run, original_argv = ra.run, sys.argv
        ra.run = lambda command, log_path: commands.append((command[1:], os.path.relpath(log_path, root).replace(os.sep, '/'))) or 0
        sys.argv = ['run_analyses.py', '--data_root', root, *flags]
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                ra.main()
        except SystemExit as error:
            code = error.code
        finally:
            ra.run, sys.argv = original_run, original_argv
        return root, commands, code

    @staticmethod
    def option(command, name):
        return command[command.index(name) + 1] if name in command else None

    def test_without_the_new_options_the_commands_are_the_ones_of_a_single_seed(self):
        root, commands, code = self.call('--stages', 'noise', 'sweep')
        self.assertEqual(code, 0)
        (noise, noise_log), (sweep, sweep_log) = commands
        self.assertEqual((noise_log, sweep_log), ('analyses/noise.txt', 'analyses/sweep.txt'))
        self.assertEqual(self.option(noise, '--output_dir'), os.path.join(root, 'analyses', 'noise'))
        self.assertEqual(self.option(sweep, '--output_dir'), os.path.join(root, 'analyses', 'scale_sweep'))
        self.assertIsNone(self.option(sweep, '--extra_args'))
        _, commands, _ = self.call('--stages', 'sweep', '--keep_batchnorm')
        self.assertEqual(self.option(commands[0][0], '--extra_args'), '--disable_early_stopping --keep_batchnorm')

    def test_each_seed_uses_its_split_its_models_and_its_folder(self):
        root, commands, code = self.call('--stages', 'noise', '--noise_seeds', '0', '3', '--models_dir', 'compressed_models_consistent')
        self.assertEqual(code, 0)
        for (command, log), seed in zip(commands, (0, 3)):
            self.assertEqual(log, f'analyses/noise_seed{seed}.txt')
            self.assertEqual(self.option(command, '--data_dir'), os.path.join(root, f'split_{seed}'))
            self.assertTrue(self.option(command, '--qat_model_path').endswith(f'qat_pytorch_model_exp10040{seed}.pth'))
            self.assertEqual(self.option(command, '--seed'), str(seed))
            self.assertEqual(self.option(command, '--output_dir'), os.path.join(root, 'analyses', 'noise', f'seed_{seed}'))

    def test_the_sweep_of_each_seed_follows_the_protocol_of_the_runs(self):
        root, commands, code = self.call('--stages', 'sweep', '--sweep_seeds', '0', '1', '--keep_batchnorm', '--consistent_weight_quantizer',
                                         '--out_dir', 'analyses_consistent')
        self.assertEqual(code, 0)
        for (command, log), seed in zip(commands, (0, 1)):
            self.assertEqual(log, f'analyses_consistent/sweep_seed{seed}.txt')
            self.assertEqual(self.option(command, '--data_dir'), os.path.join(root, f'split_{seed}'))
            self.assertEqual(self.option(command, '--output_dir'), os.path.join(root, 'analyses_consistent', 'scale_sweep', f'seed_{seed}'))
        base = '--disable_early_stopping --keep_batchnorm --consistent_weight_quantizer'
        self.assertEqual(self.option(commands[0][0], '--extra_args'), base)
        self.assertEqual(self.option(commands[1][0], '--extra_args'), base + ' --skip_autogluon_eval')   # the predictor saw split_0 only

    def test_an_existing_stage_log_is_kept_and_the_stage_is_not_run(self):
        root = tempfile.mkdtemp()
        os.makedirs(os.path.join(root, 'analyses'))
        with open(os.path.join(root, 'analyses', 'noise_seed1.txt'), 'w', encoding='utf-8') as handle:
            handle.write('first run')
        _, commands, code = self.call('--stages', 'noise', '--noise_seeds', '0', '1', root=root)
        self.assertEqual([log for _, log in commands], ['analyses/noise_seed0.txt'])
        self.assertEqual(code, 1)
        with open(os.path.join(root, 'analyses', 'noise_seed1.txt'), encoding='utf-8') as handle:
            self.assertEqual(handle.read(), 'first run')

    def test_the_consistent_quantizer_needs_its_own_output_folder(self):
        _, commands, code = self.call('--stages', 'sweep', '--consistent_weight_quantizer')
        self.assertEqual((commands, code), ([], 2))


class RankingTests(unittest.TestCase):
    """utils/ranking.py: only the algorithms that rank correctly are offered, and the ranking puts the decisive feature first."""

    @staticmethod
    def frame():
        rng = np.random.default_rng(0)
        y = pd.Series(rng.integers(0, 2, 400))
        return pd.DataFrame({'a': rng.random(400), 'b': rng.random(400), 'signal': y + 0.01 * rng.random(400), 'c': rng.random(400)}), y

    def test_only_the_supported_algorithms_are_offered(self):
        from utils import ranking
        self.assertEqual(ranking.get_all_ranking_algorithms(), ('autogluon_sbe', 'autogluon_sfs', 'custom_sbe', 'custom_sfs'))
        for name in ranking.get_all_ranking_algorithms():
            self.assertTrue(callable(ranking.get_ranking_algorithm(name)))
        for name in ('rf_sbe', 'rf_sfs', 'pca_sbe', 'pca_sfs'):
            self.assertFalse(hasattr(ranking, name), name)

    def test_the_decisive_feature_comes_first_in_both_directions(self):
        from unittest import mock
        from utils import ranking
        X, y = self.frame()

        def accuracy_of(predictor, frame, labels, model, subset=None):          # the model is only as good as 'signal' makes it
            return {'accuracy': 0.99 if 'signal' in subset else 0.5 + 0.001 * len(subset)}

        with mock.patch.object(ranking, 'test_model_on_subset', accuracy_of):
            backward = ranking.custom_sbe(X, y, list(X.columns), cpus=1)       # drop one feature at a time
            forward = ranking.custom_sfs(X, y, ['a'], cpus=1)                  # add one feature at a time
        self.assertEqual(max(backward, key=backward.get), 'signal')
        self.assertEqual(max(forward, key=forward.get), 'signal')

    def test_the_autogluon_ranking_does_not_modify_the_frame_of_the_caller(self):
        from utils import ranking
        X, y = self.frame()
        seen = {}

        class Predictor:
            def feature_importance(self, frame, features=None, **kwargs):
                seen['columns'] = list(frame.columns)
                return pd.DataFrame({'importance': [0.1] * len(features)}, index=features)

        scores = ranking.autogluon_sbe(X, y, list(X.columns), predictor=Predictor())
        self.assertIn('Label', seen['columns'])                                  # the predictor got the labels...
        self.assertNotIn('Label', X.columns)                                     # ...and the caller's frame did not change
        self.assertEqual(sorted(scores), sorted(X.columns))


class CheckpointLoadingTests(unittest.TestCase):
    """Every torch.load says whether it may unpickle arbitrary objects, and the FP32 state dicts are read without that."""

    UNPICKLES = {'examples/CICIDS2017/scripts/build_tradeoff_table.py', 'examples/CICIDS2017/scripts/robustness_noise_eval.py',
                 'examples/CICIDS2017/scripts/utils/quantization.py', 'examples/CICIDS2017/scripts/utils/cpu_loading.py',
                 'examples/IoT_test/m5stack_ids_eval/device_bench/reference_predictions.py', 'examples/IoT_test/m5stack_ids_eval/export_qat_int8.py',
                 'tests/test_pipeline.py'}      # the files that read a converted INT8 checkpoint or AutoGluon's own pickle

    def torch_loads(self):
        found = []
        for folder, directories, files in os.walk(ROOT):
            directories[:] = [name for name in directories if name not in ('.git', '__pycache__')]
            for name in files:
                if not name.endswith('.py'):
                    continue
                path = pathlib.Path(folder) / name
                for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'load'
                            and isinstance(node.func.value, ast.Name) and node.func.value.id == 'torch'):
                        value = {keyword.arg: keyword.value for keyword in node.keywords}.get('weights_only')
                        found.append((path.relative_to(ROOT).as_posix(), node.lineno, value.value if isinstance(value, ast.Constant) else None))
        return found

    def test_every_load_states_weights_only_and_only_the_int8_readers_turn_it_off(self):
        loads = self.torch_loads()
        self.assertGreater(len(loads), 12)
        self.assertEqual([f'{path}:{line}' for path, line, value in loads if value is None], [], 'weights_only is not stated')
        self.assertEqual(sorted({path for path, line, value in loads if value is False} - self.UNPICKLES), [],
                         'a state dict of FP32 tensors must be loaded with weights_only=True')

    def test_the_fp32_exporter_does_not_run_code_stored_in_a_checkpoint(self):
        import torch
        folder = tempfile.mkdtemp()
        marker, model, header = os.path.join(folder, 'ran'), os.path.join(folder, 'evil.pth'), os.path.join(folder, 'evil.h')

        class RunsCode:
            def __reduce__(self):
                return (pathlib.Path(marker).touch, ())         # harmless: only creates a file when the pickle is executed

        torch.save({'main_block.0.weight': RunsCode()}, model)
        torch.load(model, map_location='cpu', weights_only=False)
        self.assertTrue(os.path.exists(marker), 'control: an unrestricted load runs the code')
        os.remove(marker)
        result = run([sys.executable, DEVICE / 'export_mlp_to_header.py', '--model_path', model, '--output_header', header, '--model_name', 'net', '--assume_relu'])
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(os.path.exists(marker))
        self.assertFalse(os.path.exists(header))


class DependenciesTests(unittest.TestCase):
    """requirements.txt declares what the code imports (and nothing it does not use), and constraints.txt agrees with it."""

    DISTRIBUTION = {'sklearn': 'scikit-learn', 'serial': 'pyserial', 'autogluon': 'autogluon.tabular'}      # import name -> distribution
    NOT_IMPORTED = {'ray', 'hyperopt', 'pyarrow', 'setuptools'}      # needed at run time by AutoGluon's hyperparameter search, not imported by this code

    @staticmethod
    def pins(path):
        lines = [line.split('#')[0].strip() for line in (ROOT / path).read_text(encoding='utf-8').splitlines()]
        return [line for line in lines if line]

    @staticmethod
    def name(requirement):
        import re
        return re.split(r'[\[=<>]', requirement)[0].lower().replace('_', '-')

    def imported_distributions(self):
        local, sources = set(), []
        for folder, directories, files in os.walk(ROOT):
            directories[:] = [name for name in directories if name not in ('.git', '__pycache__')]
            local.update(directories)
            for name in files:
                if name.endswith('.py'):
                    local.add(name[:-3])
                    sources.append(pathlib.Path(folder) / name)
        found = set()
        for path in sources:
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                modules = [alias.name for alias in node.names] if isinstance(node, ast.Import) else (
                    [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module else [])
                for module in modules:
                    top = module.split('.')[0]
                    if top not in sys.stdlib_module_names and top not in local:
                        found.add(self.DISTRIBUTION.get(top, top))
        return found

    @unittest.skipUnless(hasattr(sys, 'stdlib_module_names'), 'needs Python 3.10 or later')
    def test_requirements_declare_what_the_code_imports_and_nothing_else(self):
        declared = {self.name(line) for line in self.pins('requirements.txt')}
        imported = {name.lower().replace('_', '-') for name in self.imported_distributions()}
        self.assertEqual(imported - declared, set(), 'imported but not declared')
        self.assertEqual(declared - imported - self.NOT_IMPORTED, set(), 'declared but never imported')

    def test_constraints_are_the_complete_pins_and_agree_with_requirements(self):
        import re
        constraints = self.pins('constraints.txt')
        self.assertTrue(all(re.fullmatch(r'[A-Za-z0-9_.\-]+==[A-Za-z0-9_.!+\-]+', line) for line in constraints), constraints)
        versions = {self.name(line): line.split('==')[1] for line in constraints}
        self.assertEqual(len(versions), len(constraints), 'a package is constrained twice')
        pinned = [line for line in self.pins('requirements.txt') if '==' in line]
        self.assertGreater(len(pinned), 10)
        for line in pinned:
            with self.subTest(line):
                self.assertEqual(versions.get(self.name(line)), line.split('==')[1])


class DeviceInputTests(unittest.TestCase):
    """prepare_test_for_device.py writes the CSV the board scripts read; with --rescale it applies Equation 2 as the firmware and the reference do."""

    RAW = [[0, 0.0, 5e-7, 0.5, 1e-7], [1, 2e-6, 1.0, 3.3e-12, 0.25], [2, 9.9e-7, 1e-6, 0.123456789, 0.0], [3, 0.3, 4.4e-8, 0.7, 1.0]]

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.folder, 'data'))
        pd.DataFrame(self.RAW, columns=['ID', 'a', 'b', 'c', 'd']).assign(Label=[0, 1, 0, 1]).to_csv(os.path.join(self.folder, 'data', 'test.csv'), index=False)

    def prepare(self, *options):
        return run([sys.executable, DEVICE / 'prepare_test_for_device.py', *options], cwd=self.folder)

    def path(self, name):
        return os.path.join(self.folder, 'data', name)

    def read(self, name):
        return pd.read_csv(self.path(name), header=None)

    def test_without_options_the_rows_are_written_as_they_are(self):
        result = self.prepare()
        self.assertEqual(result.returncode, 0, result.stderr[-600:])
        self.assertIn('Written: data/test_device.csv', result.stdout)
        expected = pd.read_csv(self.path('test.csv')).drop(columns=['ID'])        # what the script did before it had options
        with open(self.path('test_device.csv'), newline='') as handle:
            self.assertEqual(handle.read(), expected.to_csv(index=False, header=False))

    def test_rescale_applies_equation_2_in_float32_and_agrees_with_the_reference(self):
        reference = load_device_bench('reference_predictions')
        result = self.prepare('--rescale')
        self.assertEqual(result.returncode, 0, result.stderr[-600:])
        features = np.array([row[1:] for row in self.RAW], dtype=np.float32)
        expected = np.where(np.abs(features) < np.float32(1e-6), features * np.float32(1e6), features)    # the firmware: fabsf(x) < 1e-6f ? x * 1e6f : x
        written = self.read('test_device_scaled.csv')
        values = written.iloc[:, :-1].values.astype(np.float32)
        self.assertTrue(np.array_equal(values, expected))                                  # every float32 reads back exactly
        self.assertTrue(np.array_equal(values, reference.rescale_f32(features)))
        self.assertTrue((values[features >= 1e-6] == features[features >= 1e-6]).all())    # only the near-zero values change
        self.assertFalse((values[features < 1e-6] == features[features < 1e-6]).all())
        self.assertEqual(written.iloc[:, -1].tolist(), [0, 1, 0, 1])
        self.assertFalse(os.path.exists(self.path('test_device.csv')))                      # the raw file is neither written nor touched

    def test_rows_keep_the_first_rows_and_name_the_file(self):
        result = self.prepare('--rescale', '--rows', '2')
        self.assertEqual(result.returncode, 0, result.stderr[-600:])
        self.assertEqual(self.read('test_device_scaled_2.csv').shape, (2, 5))
        self.assertEqual(self.prepare('--rows', '3', '--output', 'data/three.csv').returncode, 0)
        self.assertEqual(self.read('three.csv').shape, (3, 5))

    def test_the_output_cannot_be_the_input(self):
        result = self.prepare('--output', 'data/test.csv')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('would overwrite the input', result.stderr)
        self.assertEqual(pd.read_csv(self.path('test.csv')).shape, (4, 6))


class HeaderLiteralsTests(unittest.TestCase):
    """The headers of the firmware hold every float32 weight exactly, as a valid C literal."""

    LITERAL = r'-?\d+(\.\d+)?(e[+-]?\d+)?f'

    def test_every_float32_reads_back_exactly(self):
        import re
        import torch
        import export_mlp_to_header as exporter
        rng = np.random.default_rng(0)
        weights = np.concatenate([rng.standard_normal(5000) * 0.1, rng.standard_normal(500) * 1e-4, [0.0, 1.0, -2.0, 3.0, 1e-30, 1e30, 3.4e38, 1.2e-38]])
        weights = weights.astype(np.float32)
        text = exporter.tensor_to_c_array(torch.from_numpy(weights), 'net_w_0')
        self.assertTrue(text.startswith(f'static const float net_w_0[{len(weights)}] = {{') and text.endswith('};\n'))
        tokens = text[text.index('{') + 1:text.rindex('}')].split(', ')
        self.assertEqual(len(tokens), len(weights))
        self.assertTrue(all(re.fullmatch(self.LITERAL, token) for token in tokens), [t for t in tokens if not re.fullmatch(self.LITERAL, t)][:3])
        back = np.array([np.float32(float(token[:-1])) for token in tokens])
        self.assertTrue(np.array_equal(back, weights))             # with a fixed number of decimals ("%.8f") 44 % of the weights did not read back

    def test_non_finite_values_are_refused(self):
        from c_literals import c_float
        for value in (float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                c_float(value)

    def test_the_int8_header_writes_integers_as_valid_literals(self):
        import export_qat_int8 as ex
        layer = {'weight': np.zeros((2, 3), dtype=np.int8), 'bias_i32': np.zeros(2, dtype=np.int32), 'requant': np.float32(1.0), 'in_zp': 0, 'out_zp': 0}
        path = os.path.join(tempfile.mkdtemp(), 'net.h')
        ex.write_header({'layers': [layer], 'input_scale': np.float32(2.0), 'input_zp': 0}, path, 'net', 'test')
        with open(path, encoding='utf-8') as handle:
            text = handle.read()
        self.assertIn('static const float net_input_scale = 2.0f;', text)
        self.assertIn('static const float net_requant[1] = {1.0f};', text)


class FirmwareLimitsTests(unittest.TestCase):
    """The exporters stop when the network does not fit in the firmware, even for a network that is assumed to be ReLU-only."""

    @staticmethod
    def shapes(inputs, widths):
        sizes = [inputs] + list(widths)
        return [(sizes[i + 1], sizes[i]) for i in range(len(widths))]

    def verify(self, shapes, **kwargs):
        import types
        import architecture_check as check
        return check.verify(types.SimpleNamespace(architecture_json=None, assume_relu=True), shapes, **kwargs)

    def test_the_limits_of_the_buffers(self):
        self.verify(self.shapes(64, [128, 128, 2]))                                    # exactly at the limits
        for inputs, widths, what in ((65, [8, 2], '65 inputs'), (8, [129, 2], '129 outputs'), (8, [8, 130], '130 outputs')):
            with self.subTest(what), self.assertRaises(SystemExit) as stopped:
                self.verify(self.shapes(inputs, widths))
            self.assertIn(what, str(stopped.exception))

    def test_the_number_of_layers_limits_only_the_fp32_firmware(self):
        self.verify(self.shapes(14, [98] * 11 + [2]), max_layers=12)                  # TON_IoT: 12 Linear layers fit
        self.verify(self.shapes(39, [84] * 21 + [2]))                                  # UNSW-NB15 in INT8: 22 layers, no limit
        with self.assertRaises(SystemExit) as stopped:
            self.verify(self.shapes(39, [84] * 21 + [2]), max_layers=12)               # the same network in FP32
        self.assertIn('22 Linear layers', str(stopped.exception))

    def test_the_fp32_exporter_stops_before_writing_a_header_for_a_network_that_does_not_fit(self):
        import torch
        folder = tempfile.mkdtemp()
        for layers, fits in ((12, True), (13, False)):
            state = {}
            sizes = [6] + [8] * (layers - 1) + [2]
            for n in range(layers):
                state[f'main_block.{2 * n}.weight'] = torch.zeros(sizes[n + 1], sizes[n])
                state[f'main_block.{2 * n}.bias'] = torch.zeros(sizes[n + 1])
            model, header = os.path.join(folder, f'm{layers}.pth'), os.path.join(folder, f'm{layers}.h')
            torch.save(state, model)
            result = run([sys.executable, DEVICE / 'export_mlp_to_header.py', '--model_path', model, '--output_header', header,
                          '--model_name', 'net', '--assume_relu'])
            self.assertEqual(result.returncode == 0, fits, result.stderr[-400:])
            self.assertEqual(os.path.exists(header), fits)


def load_device_bench(name):
    """A script of device_bench/ imported by path (pyserial is replaced by an empty module when it is not installed: nothing here opens a port)."""
    if 'serial' not in sys.modules:
        try:
            import serial  # noqa: F401
        except ImportError:
            sys.modules['serial'] = type(sys)('serial')
    spec = importlib.util.spec_from_file_location(name, DEVICE / 'device_bench' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DeviceRunAnalysisTests(unittest.TestCase):
    """analyze_device_run.py: the latency drift compares the first and the last tenth of the run, whatever its length."""

    @classmethod
    def setUpClass(cls):
        cls.analysis = load_device_bench('analyze_device_run')

    def test_the_last_block_is_a_tenth_of_the_run_and_not_the_remainder(self):
        for rows in (1003, 166967, 1000, 25):
            first, last, drift = self.analysis.latency_drift(np.full(rows, 7000.0))
            self.assertEqual((first, last, drift), (7000.0, 7000.0, 0.0), rows)
        series = np.full(1003, 7000.0)
        series[-100:] = 8000.0                                      # a step in the last tenth (the last 100 of 1003 rows)
        first, last, drift = self.analysis.latency_drift(series)
        self.assertEqual((first, last), (7000.0, 8000.0))
        self.assertAlmostEqual(drift, 100 * (8000 / 7000 - 1), places=9)
        half = np.full(1003, 7000.0)
        half[-50:] = 8000.0                                         # half of the last tenth: the old cut gave 3 rows (8000) and a drift of 14.3 %
        self.assertAlmostEqual(self.analysis.latency_drift(half)[2], 100 * (7500 / 7000 - 1), places=9)
        self.assertEqual(self.analysis.latency_drift(np.array([5.0, 7.0, 9.0]))[:2], (5.0, 9.0))    # fewer than ten rows: one block per row
        self.assertEqual(self.analysis.latency_drift(np.array([4.0]))[2], 0.0)

    def test_a_resumed_run_says_that_its_summary_covers_the_last_segment(self):
        folder = tempfile.mkdtemp()
        rng = np.random.default_rng(0)
        pd.DataFrame({'idx': range(1003), 'pred': rng.integers(0, 2, 1003), 'true': rng.integers(0, 2, 1003),
                      'latency_us': np.full(1003, 7000.0), 'rescale_us': np.full(1003, 5.0)}).to_csv(os.path.join(folder, 'run.csv'), index=False)
        for resumed_from, expected in ((0, False), (500, True)):
            with open(os.path.join(folder, 'run_summary.json'), 'w', encoding='utf-8') as handle:
                json.dump({'rows_sent': 503, 'rows_answered': 503, 'errors': 0, 'wall_seconds': 100.0, 'resumed_from_row': resumed_from}, handle)
            result = run([sys.executable, DEVICE / 'device_bench' / 'analyze_device_run.py', '--preds', os.path.join(folder, 'run.csv')])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual('last segment only' in result.stdout, expected)
            with open(os.path.join(folder, 'run_analysis.json'), encoding='utf-8') as handle:
                analysis = json.load(handle)
            self.assertEqual(analysis['latency_drift_pct'], 0.0)
            self.assertEqual(analysis['resumed_from_row'], resumed_from)

    def test_the_summary_of_a_resumed_evaluation_records_where_it_began(self):
        summary = load_device_bench('run_device_eval').make_summary(10, 9, 1, 12.345, 921600, 'x.csv', 500)
        self.assertEqual((summary['resumed_from_row'], summary['wall_seconds'], summary['rows_sent']), (500, 12.3, 10))
        self.assertEqual(load_device_bench('run_device_eval').make_summary(1, 1, 0, 1.0, 9600, 'x.csv')['resumed_from_row'], 0)


class CollapsePairsTests(unittest.TestCase):
    """analyze_collapse_pairs.py: the pairs of one seed from several run directories share the split, so the tests are repeated with n = splits."""

    @staticmethod
    def write(folder, name, offsets):
        directory = os.path.join(folder, name)
        os.makedirs(directory)
        fp32 = [99.0 + 0.1 * seed for seed in range(5)]
        for experiment, drop in ((3, offsets[0]), (4, offsets[1])):
            pd.DataFrame({'seed': range(5), 'normal_test_accuracy': fp32, 'qat_test_accuracy': [value - drop for value in fp32]}).to_csv(
                os.path.join(directory, f'multiseed_exp{experiment}_results.csv'), index=False)
        return directory

    def analysis(self, *directories):
        result = run([sys.executable, SCRIPTS / 'analyze_collapse_pairs.py', '--dirs', *directories, '--naive', '3', '--treated', '4'])
        self.assertEqual(result.returncode, 0, result.stderr[-800:])
        return result.stdout

    def test_pairs_that_share_a_split_are_reported_and_the_tests_are_repeated_per_seed(self):
        from scipy import stats
        folder = tempfile.mkdtemp()
        out = self.analysis(self.write(folder, 'compressed_models_t4', (10.0, 0.1)), self.write(folder, 'compressed_models_t6', (10.0, 0.1)))
        self.assertIn('10 pairs from 2 run directories', out)
        self.assertIn('5 distinct seeds, i.e. distinct data splits', out)
        self.assertIn('NOTE: the pairs of one seed from different run directories share the data split', out)
        self.assertIn('discordant pairs: naive-only 10, treated-only 0', out)                      # the analysis of the pairs, as before
        self.assertIn(f'exact McNemar one-sided p = {stats.binomtest(10, 10, 0.5, alternative="greater").pvalue:.4f}', out)
        self.assertIn(f'per seed (pairs of a seed averaged, n = 5 splits)', out)
        self.assertIn(f'exact McNemar one-sided p = {stats.binomtest(5, 5, 0.5, alternative="greater").pvalue:.4f}', out)    # 1/32, not 1/1024

    def test_a_single_run_directory_has_no_shared_splits(self):
        out = self.analysis(self.write(tempfile.mkdtemp(), 'compressed_models', (10.0, 0.1)))
        self.assertIn('5 pairs from 1 run directories', out)
        self.assertNotIn('NOTE:', out)
        self.assertIn('per seed (pairs of a seed averaged, n = 5 splits)', out)


class DatasetDetectionTests(unittest.TestCase):
    """dataset_creator.py recognises the dataset by the nearest component of the path of its data directory."""

    def test_the_nearest_folder_that_names_a_dataset_decides(self):
        import dataset_creator as dc
        cases = {'/data/UNSW_NB15/original': 'unsw_nb15', 'C:\\data\\TON_IoT\\original': 'ton_iot', '/data/CICIDS2017_improved': 'cicids2017_improved',
                 '/data/CICIDS2017/original': 'cicids2017', '/data/UNSW_NB15_nosttl/original': 'unsw_nb15', '/data/ics-d2': 'ics-d2',
                 '/runs/CICIDS2017_improved_results/TON_IoT/original': 'ton_iot',        # the folder above names another dataset
                 '/runs/unsw_nb15_trials/TON_IoT_dropnum/original': 'ton_iot', 'C:\\unsw-nb15\\ciciot2023\\original': 'ciciot2023'}
        for path, key in cases.items():
            with self.subTest(path):
                self.assertEqual(dc.dataset_key(path), key)

    def test_parameters_and_attack_column_follow_the_same_dataset(self):
        import dataset_creator as dc
        path = '/runs/unsw_nb15_trials/TON_IoT/original'
        self.assertEqual(dc.get_dataset_parameters(path)[2], ['type', 'ts', 'src_ip', 'src_port', 'dst_ip', 'dst_port'])
        self.assertEqual(dc.get_attack_column(path), 'type')
        self.assertEqual(dc.get_attack_column('/data/UNSW_NB15/original'), 'attack_cat')
        self.assertIsNone(dc.get_attack_column('/data/CICIDS2017_improved/original'))

    def test_a_path_that_names_no_dataset_is_refused(self):
        import dataset_creator as dc
        with self.assertRaises(ValueError):
            dc.get_dataset_parameters('/data/mystery/original')
        self.assertIsNone(dc.get_attack_column('/data/mystery/original'))


class RetiredExperimentTests(unittest.TestCase):
    """Experiment 5 is implemented but retired: nothing that runs by default needs it, and a missing experiment does not lose the others."""

    def test_the_reported_experiments_do_not_include_the_retired_one(self):
        from utils.experiments import EXPERIMENTS, PAPER_EXPERIMENTS, SELECTS_FEATURES
        self.assertEqual(PAPER_EXPERIMENTS, (1, 2, 3, 4))
        self.assertIn(5, EXPERIMENTS)
        self.assertEqual(SELECTS_FEATURES, (5,))

    @unittest.skipUnless(shutil.which('bash'), 'bash is not available')
    def test_the_cluster_script_runs_by_default_the_experiments_of_the_study(self):
        script = 'cluster/submit_experiments.sh'
        if subprocess.run(['bash', '-n', script], cwd=ROOT, capture_output=True).returncode != 0:
            self.skipTest('this bash cannot read the script')
        result = subprocess.run(['bash', script, 'TON_IoT', '--dry-run'], cwd=ROOT, capture_output=True, text=True,
                                env=dict(os.environ, PROJECT_DIR='/p/automl_nids'))
        text = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, text[-400:])
        for n in (1, 2, 3, 4, 6, 7, 8):
            self.assertIn(f'--job-name=ton-exp{n} ', text)
        self.assertNotIn('--job-name=ton-exp5 ', text)
        self.assertNotIn('-rank', text)                                                  # no feature ranking without Experiment 5
        self.assertIn('--stages ptq equivalence noise resolution tradeoff engines', text)

    def test_an_experiment_without_results_is_skipped_and_reported(self):
        import contextlib
        import io
        available, = functions_of('evaluate_checkpoint_metrics.py', 'available_experiments', os=os)
        folder = tempfile.mkdtemp()
        for n in (1, 2):
            open(os.path.join(folder, f'multiseed_exp{n}_results.csv'), 'w').close()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(available(folder, [1, 2, 3, 4, 5]), [1, 2])
        self.assertEqual(output.getvalue().count('WARNING: no results of experiment'), 3)


class DefinitionTests(unittest.TestCase):
    def test_experiment_numbers_round_trip(self):
        from utils.experiments import EXPERIMENTS, experiment_number, split_experiment_number
        for base in EXPERIMENTS:
            for seed in range(5):
                self.assertEqual(split_experiment_number(experiment_number(base, seed)), (base, seed))

    def test_analysis_flags_follow_the_experiment_definitions(self):
        import run_analyses as ra
        self.assertEqual(ra.input_flags(1), [])
        self.assertEqual(ra.input_flags(3), [])
        self.assertEqual(ra.input_flags(4), ['--scale_close_to_zero'])
        self.assertEqual(ra.input_flags(6), ['--preprocess', 'standard'])
        self.assertEqual(ra.input_flags(8), ['--preprocess', 'quantile'])
        self.assertEqual(sorted(ra.EQUIVALENCE_EXPERIMENTS), [1, 2, 3, 4, 9, 10, 11, 12, 14, 15])  # no feature selection, no other representation

    def test_every_python_file_parses_and_every_shell_script_is_valid(self):
        for path in ROOT.rglob('*.py'):
            if '.git' not in path.parts:
                ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        if shutil.which('bash'):
            for path in list((ROOT / 'cluster').glob('*.sh')) + list((ROOT / 'cluster').glob('*.sbatch')):
                self.assertEqual(run(['bash', '-n', path]).returncode, 0, path.name)


if __name__ == '__main__':
    unittest.main()
