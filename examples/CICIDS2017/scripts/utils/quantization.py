"""
Helpers for the scripts that convert or run INT8 models. This module only needs PyTorch (no AutoGluon), so it can be imported anywhere.
"""
import contextlib
import copy
import csv

import torch
import torch.nn as nn
from torch.ao.quantization import DeQuantStub, FakeQuantize, FakeQuantizeBase, HistogramObserver, QConfig, QuantStub

# The engine that runs every reported INT8 number. The QAT configuration stays 'qnnpack' (uint8 activations, symmetric per-tensor int8 weights),
# which is the arithmetic the firmware implements (one requantization multiplier per layer); onednn executes it without the 16-bit saturation of
# the x86/fbgemm AVX2 kernels, and it is the engine against which the integer emulation of the firmware was checked.
DEFAULT_ENGINE = 'onednn'


def set_quantized_engine(name=DEFAULT_ENGINE):
    """Pin torch.backends.quantized.engine explicitly instead of inheriting PyTorch's default (x86), and return its name."""
    supported = torch.backends.quantized.supported_engines
    if name not in supported:
        raise SystemExit(f'quantized engine {name!r} is not available in this PyTorch build (supported: {supported})')
    torch.backends.quantized.engine = name
    return name


@contextlib.contextmanager
def frozen_observers(model):
    """Freeze, for the duration of the block, the observers of every fake-quantizer of `model`, and give each one its previous state back afterwards.

    The observers of a QAT model keep updating in eval() mode (eval() only changes layers such as Dropout or BatchNorm). Scoring a split with them
    enabled re-estimates the quantization ranges on that split and leaves the model with those ranges: in the training loop, that made the validation
    pass change the parameters the next epoch started from and the ones saved with the checkpoint. A model without fake-quantizers (the FP32 one)
    is not affected."""
    quantizers = [module for module in model.modules() if isinstance(module, FakeQuantizeBase)]
    enabled = [quantizer.observer_enabled.clone() for quantizer in quantizers]
    for quantizer in quantizers:
        quantizer.disable_observer()
    try:
        yield
    finally:
        for quantizer, value in zip(quantizers, enabled):
            quantizer.observer_enabled.copy_(value)


class FloatFirstLayerWrapper(nn.Module):
    """A quantization wrapper whose first Linear, and the layers up to the next Linear, stay in float32 (mixed precision): the input is not quantized,
    and the QuantStub observes the activations that enter the second Linear. The attribute names are those of QATWrapper (quant, model, dequant), so an
    FP32 state dict loads into `model` the same way. `model` is a network with its layers in `model.main_block`."""

    def __init__(self, model):
        super().__init__()
        self.quant = QuantStub()
        self.model = model
        self.dequant = DeQuantStub()
        linears = [index for index, layer in enumerate(model.main_block) if isinstance(layer, nn.Linear)]
        if len(linears) < 2:
            raise ValueError('a float first layer needs a network with at least two Linear layers')
        self.float_layers = linears[1]          # the modules of main_block before this index run in float32

    def keep_first_layer_float(self):
        """Call after assigning self.qconfig and before prepare_qat: the float modules get no configuration, so they are never fake-quantized or converted."""
        for index in range(self.float_layers):
            self.model.main_block[index].qconfig = None

    def forward(self, x):
        for index, layer in enumerate(self.model.main_block):
            if index == self.float_layers:
                x = self.quant(x)
            x = layer(x)
        return self.dequant(x)


def is_float_first_layer(state_dict, main_block):
    """Whether the checkpoint `state_dict` of a converted model keeps its first Linear in float32: a float Linear stores 'weight', a quantized one
    stores packed parameters. `main_block` is the float network the checkpoint belongs to."""
    first = next(index for index, layer in enumerate(main_block) if isinstance(layer, nn.Linear))
    return f'model.main_block.{first}.weight' in state_dict


def histogram_activation_qconfig(qconfig):
    """The qnnpack QAT configuration `qconfig` with the activations, the input included, fake-quantized with a HistogramObserver (the observer of
    PyTorch's qnnpack post-training configuration) on the same uint8 grid, instead of the moving-average min/max. The weight quantizer is not touched.
    The observer accumulates a histogram of everything it has seen during training and is several times slower than the default one."""
    activation = FakeQuantize.with_args(observer=HistogramObserver, quant_min=0, quant_max=255, dtype=torch.quint8,
                                        qscheme=torch.per_tensor_affine, reduce_range=False)
    return QConfig(activation=activation, weight=qconfig.weight)


def consistent_weight_qconfig(qconfig):
    """The QAT configuration `qconfig` with a weight fake-quantizer that rounds the weights on exactly the grid convert() will use.

    The default QAT configurations quantize the weights with FusedMovingAvgObsFakeQuantize, whose fused kernel derives the symmetric int8 scale as
    max(max / 127, |min| / 128) (measured with PyTorch 2.1 on the CPU) while convert() takes it from the observer, max(|min|, max) / 127.5: the
    fake-quantized network is trained and scored on a weight grid 0.39 % coarser (largest weight positive) or finer (largest weight negative) than
    the one of the converted model. Harmless in a well-conditioned layer, but a layer with weights of hundreds and a large requantization
    multiplier (the first Linear after folding a BatchNorm) turns it into tens of LSB of error. The plain FakeQuantize with the same observer and
    the same keywords takes its scale from observer.calculate_qparams(), which is what convert() reads. The activations keep their fused
    quantizer (their scale and zero point match the converted model's). Returns `qconfig` itself when its weight quantizer is not the fused one
    (nothing to change), so `result is qconfig` tells the caller the option had no effect."""
    from torch.ao.quantization import FakeQuantize, QConfig
    partial = getattr(qconfig.weight, 'p', None)
    quantizer_class = getattr(partial, 'func', None)
    if getattr(quantizer_class, '__name__', '') != 'FusedMovingAvgObsFakeQuantize':
        return qconfig
    return QConfig(activation=qconfig.activation, weight=FakeQuantize.with_args(**dict(partial.keywords)))


# ---------------------------------------------------------------------------------------------------------------------------------------
# Which part of the quantization costs accuracy? (quantization_ablation.py)
#
# Each helper applies ONE part of what the converted INT8 model does to an already trained FP32 network, in floating point, so that the three
# parts can be measured separately on the same checkpoint: the input rounded to the uint8 grid of the Quantize op, the Linear weights rounded to the
# symmetric int8 grid of the converted Linear. The activations between layers are not isolated here; the real post-training INT8 model (all parts
# at once) is measured by the script with PyTorch's own quantization.
# ---------------------------------------------------------------------------------------------------------------------------------------
def uint8_grid_from_range(minimum, maximum):
    """(scale, zero point) of a per-tensor affine uint8 quantizer for the range [minimum, maximum], as PyTorch's MinMaxObserver derives them
    (the range always contains 0)."""
    low = torch.tensor(min(float(minimum), 0.0), dtype=torch.float32)       # float32 like the observer: the zero point of a range that ends
    high = torch.tensor(max(float(maximum), 0.0), dtype=torch.float32)      # in an exact tie (-1, 1) depends on it
    scale = torch.clamp((high - low) / 255.0, min=float(torch.finfo(torch.float32).eps))
    zero_point = int(torch.clamp(0 - torch.round(low / scale), 0, 255))
    return float(scale), zero_point


def round_to_uint8_grid(inputs, scale, zero_point):
    """What the Quantize op of the INT8 model and the dequantization right after it do to the input: round to the uint8 grid (scale, zero point),
    clamping what falls outside the range."""
    return torch.fake_quantize_per_tensor_affine(inputs, float(scale), int(zero_point), 0, 255)


def with_int8_weights(model):
    """A copy of an FP32 network whose Linear weights are rounded to the symmetric per-tensor int8 grid that the post-training conversion gives
    them (scale = max|W| / 127.5, range -128..127); the biases stay in float. The model itself is not touched."""
    clone = copy.deepcopy(model)
    with torch.no_grad():
        for module in clone.modules():
            if isinstance(module, nn.Linear):
                scale = max(float(module.weight.abs().max()), 1e-12) / 127.5
                module.weight.copy_(torch.fake_quantize_per_tensor_affine(module.weight, scale, 0, -128, 127))
    return clone


def read_input_grid(int8_checkpoint_path):
    """(scale, zero point) of the input Quantize op stored in the state_dict of a converted INT8 model (keys quant.scale / quant.zero_point), or
    None when the file or those keys are missing."""
    import os
    if not os.path.isfile(int8_checkpoint_path):
        return None
    state = torch.load(int8_checkpoint_path, map_location='cpu', weights_only=False)  # a converted INT8 state dict holds packed quantized parameters, which weights_only=True cannot read: load only checkpoints you produced
    if 'quant.scale' not in state or 'quant.zero_point' not in state:
        return None
    return float(state['quant.scale'].reshape(-1)[0]), int(state['quant.zero_point'].reshape(-1)[0])


def fold_batchnorm_into_next_linear(model):
    """Fold, in place, every BatchNorm1d of an AutoGluon-style network into the Linear that follows it, and return how many were folded.

    AutoGluon places the normalization before the Linear (BN -> Dropout -> Linear), so Linear+BN fusion (`fuse_modules_qat`) does not apply; in
    inference the BN is an affine map per input feature, y = s * x + t with s = gamma / sqrt(var + eps) and t = beta - s * mean, which gives
    W' = W * s (column-wise) and b' = b + W t. Each folded BatchNorm1d is replaced by nn.Identity() so the layer indices (and therefore the
    state_dict keys) stay those of the BatchNorm-free replica. Only Dropout/Identity may sit between the BN and its Linear. Use it on a trained
    model: the running statistics are the ones that are folded."""
    sequence = model.main_block if hasattr(model, 'main_block') else model
    folded = 0
    for index in range(len(sequence)):
        layer = sequence[index]
        if not isinstance(layer, nn.BatchNorm1d):
            continue
        target = None
        for later in range(index + 1, len(sequence)):
            candidate = sequence[later]
            if isinstance(candidate, nn.Linear):
                target = candidate
                break
            if not isinstance(candidate, (nn.Dropout, nn.Identity)):
                raise ValueError(f'BatchNorm1d at {index} is followed by {type(candidate).__name__} before any Linear: it cannot be folded')
        if target is None:
            raise ValueError(f'BatchNorm1d at {index} has no Linear after it')
        if target.in_features != layer.num_features:
            raise ValueError(f'BatchNorm1d({layer.num_features}) at {index} does not match the next Linear ({target.in_features} inputs)')
        with torch.no_grad():
            scale = layer.weight.double() / torch.sqrt(layer.running_var.double() + layer.eps) if layer.affine else \
                1.0 / torch.sqrt(layer.running_var.double() + layer.eps)
            shift = (layer.bias.double() if layer.affine else 0.0) - scale * layer.running_mean.double()
            weight = target.weight.double()
            target.bias.copy_((target.bias.double() + weight @ shift).to(target.bias.dtype))
            target.weight.copy_((weight * scale.unsqueeze(0)).to(target.weight.dtype))
        sequence[index] = nn.Identity()
        folded += 1
    return folded


# ---------------------------------------------------------------------------------------------------------------------------------------
# Where does the converted INT8 model stop reproducing the fake-quantized one?
#
# autogluon_to_pytorch_qat.py reports the accuracy of the fake-quantized model (what the QAT optimized) and of the model that convert() builds
# from it. When the two differ (a BatchNorm-folded network lost up to 44 pp in the conversion although the fake-quantized model was fine), the
# question is which stage introduces the difference. compare_fake_quantized_and_int8() answers it stage by stage on the test rows:
#   * "cumulative": the output of each stage of the INT8 model against the output of the same stage of the fake-quantized model (errors add up);
#   * "local": each INT8 stage fed with the input the fake-quantized model gave that stage (quantized with the INT8 parameters of that input), so
#     what is measured is only what that stage adds. The size of a difference is given in LSB, i.e. in quantization steps of the INT8 output;
#   * the quantization parameters (scale, zero point) each model uses at the output of the stage (convert() drops the observer of a Tanh and uses
#     the fixed parameters of the quantized tanh, scale 1/128 and zero point 128; a ReLU keeps those of the Linear before it);
#   * how far the input the fake-quantized model gives a stage is from the grid the INT8 model uses (0 when both quantize that activation alike);
#   * per Linear: the weight scales of both models, the weights that fall on code 0 or at the saturation of int8, and whether the bias fits the
#     int32 accumulator of the kernels (bias / (input scale * weight scale) must stay below 2**31);
#   * the logits: the mean margin logit(attack) - logit(normal) of each class in both models, and the rows whose decision changes.
# It reads the models and never changes them (hooks are removed, weight fake-quantizers are copied before they are called).
# ---------------------------------------------------------------------------------------------------------------------------------------
_PASS_THROUGH = ('Identity', 'Dropout')


def _stage_names(model):
    """quant -> model.main_block.<i> -> dequant of a QATWrapper(AutoReplicatedNN), without the layers that do nothing at inference."""
    if not (hasattr(model, 'quant') and hasattr(model, 'dequant') and hasattr(getattr(model, 'model', None), 'main_block')):
        raise ValueError('the conversion diagnostic expects a QATWrapper around an AutoReplicatedNN (quant, model.main_block, dequant)')
    names = ['quant'] + [f'model.main_block.{i}' for i in range(len(model.model.main_block))] + ['dequant']
    return [name for name in names if type(model.get_submodule(name)).__name__ not in _PASS_THROUGH]


def _fake_qparams(module):
    """(scale, zero point) of the output fake-quantizer of a QAT module, or None when it has none."""
    post = getattr(module, 'activation_post_process', None)
    if post is None or not hasattr(post, 'scale'):
        return None
    return float(post.scale.reshape(-1)[0]), int(post.zero_point.reshape(-1)[0])


def _weight_report(fake_module, int8_module, input_scale, output_scale):
    weight_quantizer = copy.deepcopy(fake_module.weight_fake_quant)
    weight_quantizer.disable_observer()                       # calling the copy must not move the observer of the model
    fake_scales = weight_quantizer.scale.detach().float().reshape(-1).clone()   # the scale the fake-quantized model rounds the weights with
    with torch.no_grad():
        fake_weight = weight_quantizer(fake_module.weight.detach())       # what the fake-quantized model multiplies by, whatever scale it uses
    int8_weight = int8_module.weight()
    if int8_weight.qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric):
        int8_scales = torch.tensor([float(int8_weight.q_scale())])
        scale_grid = int8_scales
    else:                                                     # per-channel weights (x86 / fbgemm configuration): one scale per output row
        int8_scales = int8_weight.q_per_channel_scales().float()
        scale_grid = int8_scales.reshape(-1, 1)
    weight_scale = float(int8_scales.mean())
    codes = int8_weight.int_repr()
    difference = (int8_weight.dequantize() - fake_weight).abs() / scale_grid
    bias = int8_module.bias()
    return {
        'weight_scale_int8': weight_scale,
        'weight_scale_fake_over_int8': float((fake_scales / int8_scales).mean()),
        'weight_max_diff_lsb': float(difference.max()),
        'weight_codes_differ_fraction': float((difference >= 0.5).float().mean()),
        'weight_max_abs': float(fake_module.weight.detach().abs().max()),
        'weight_zero_fraction': float((codes == 0).float().mean()),
        'weight_saturated_fraction': float((codes.abs() >= 127).float().mean()),
        'requant_scale': input_scale * weight_scale / output_scale,
        'bias_over_int32': float(bias.abs().max() / (input_scale * weight_scale) / 2 ** 31) if bias is not None else 0.0,
    }


def compare_fake_quantized_and_int8(fake_model, int8_model, loader, max_rows=0):
    """Compare a fake-quantized QATWrapper (observers frozen) with the INT8 model convert() built from it, on the rows of `loader` (an iterable of
    (inputs, labels) on the CPU; max_rows=0 reads all of it). Returns {'rows', 'stages': [dict per stage], 'decision': dict}."""
    fake_model.eval()
    int8_model.eval()
    names = _stage_names(fake_model)
    if names != _stage_names(int8_model):
        raise ValueError(f'the two models do not have the same stages: {names} against {_stage_names(int8_model)}')

    recording = [True]
    fake_io, int8_io, handles = {}, {}, []

    def fake_hook(name):
        def hook(module, inputs, output):
            if recording[0]:
                fake_io[name] = (inputs[0].detach(), output.detach())
        return hook

    def int8_hook(name):
        def hook(module, inputs, output):
            if recording[0]:
                source = inputs[0]
                input_q = (source.q_scale(), source.q_zero_point(), source.dtype) if source.is_quantized else None
                output_q = (output.q_scale(), output.q_zero_point()) if output.is_quantized else None
                int8_io[name] = (input_q, output.dequantize() if output.is_quantized else output.detach(), output_q)
        return hook

    for name in names:
        handles.append(fake_model.get_submodule(name).register_forward_hook(fake_hook(name)))
        handles.append(int8_model.get_submodule(name).register_forward_hook(int8_hook(name)))

    zero = {'count': 0, 'cum_sum': 0.0, 'cum_max': 0.0, 'cum_ge1': 0, 'loc_count': 0, 'loc_sum': 0.0, 'loc_max': 0.0, 'loc_ge1': 0,
            'off_sum': 0.0, 'off_max': 0.0}
    acc = {name: dict(zero) for name in names}
    margin = {label: {'fake': 0.0, 'int8': 0.0, 'rows': 0} for label in (0, 1)}
    decision = {'rows': 0, 'agree': 0, 'fake_attack_int8_normal': 0, 'fake_normal_int8_attack': 0, 'fake_correct': 0, 'int8_correct': 0}
    int8_qparams, input_scales, rows = {}, {}, 0
    try:
        with torch.no_grad():
            for inputs, labels in loader:
                if max_rows:
                    inputs, labels = inputs[:max_rows - rows], labels[:max_rows - rows]
                if len(inputs) == 0:
                    break
                rows += len(inputs)
                recording[0] = True
                fake_out = fake_model(inputs)
                int8_out = int8_model(inputs)
                recording[0] = False

                previous_lsb = None
                for name in names:
                    fake_in, fake_stage_out = fake_io[name]
                    input_q, int8_stage_out, output_q = int8_io[name]
                    lsb = output_q[0] if output_q is not None else previous_lsb      # DeQuantStub: the steps of the last Linear
                    previous_lsb = lsb
                    int8_qparams[name] = output_q
                    if input_q is not None:
                        input_scales[name] = input_q[0]
                    a = acc[name]
                    cumulative = (int8_stage_out.double() - fake_stage_out.double()).abs() / lsb
                    a['count'] += cumulative.numel()
                    a['cum_sum'] += float(cumulative.sum())
                    a['cum_max'] = max(a['cum_max'], float(cumulative.max()))
                    a['cum_ge1'] += int((cumulative >= 0.999).sum())
                    if input_q is not None and output_q is not None:
                        int8_module = int8_model.get_submodule(name)
                        quantized_in = torch.quantize_per_tensor(fake_in.float(), input_q[0], input_q[1], input_q[2])
                        local = (int8_module(quantized_in).dequantize().double() - fake_stage_out.double()).abs() / lsb
                        off_grid = (quantized_in.dequantize().double() - fake_in.double()).abs() / input_q[0]
                        a['loc_count'] += local.numel()
                        a['loc_sum'] += float(local.sum())
                        a['loc_max'] = max(a['loc_max'], float(local.max()))
                        a['loc_ge1'] += int((local >= 0.999).sum())
                        a['off_sum'] += float(off_grid.sum())
                        a['off_max'] = max(a['off_max'], float(off_grid.max()))

                if fake_out.shape[1] == 2:
                    fake_pred, int8_pred = fake_out.argmax(1), int8_out.argmax(1)
                    decision['rows'] += len(inputs)
                    decision['agree'] += int((fake_pred == int8_pred).sum())
                    decision['fake_attack_int8_normal'] += int(((fake_pred == 1) & (int8_pred == 0)).sum())
                    decision['fake_normal_int8_attack'] += int(((fake_pred == 0) & (int8_pred == 1)).sum())
                    decision['fake_correct'] += int((fake_pred == labels).sum())
                    decision['int8_correct'] += int((int8_pred == labels).sum())
                    for label in (0, 1):
                        mask = labels == label
                        margin[label]['rows'] += int(mask.sum())
                        margin[label]['fake'] += float((fake_out[mask, 1] - fake_out[mask, 0]).double().sum())
                        margin[label]['int8'] += float((int8_out[mask, 1] - int8_out[mask, 0]).double().sum())
    finally:
        for handle in handles:
            handle.remove()

    stages, effective = [], None
    for name in names:
        a, fake_module, int8_module = acc[name], fake_model.get_submodule(name), int8_model.get_submodule(name)
        own = _fake_qparams(fake_module)
        effective = own if own is not None else (None if name == 'dequant' else effective)     # a ReLU keeps the grid of the Linear before it
        output_q = int8_qparams[name]
        differ = bool(effective is not None and output_q is not None and
                      (abs(effective[0] - output_q[0]) > 1e-3 * output_q[0] or effective[1] != output_q[1]))
        row = {
            'stage': name, 'type': type(int8_module).__name__,
            'fake_scale': effective[0] if effective else None, 'fake_zero_point': effective[1] if effective else None,
            'int8_scale': output_q[0] if output_q else None, 'int8_zero_point': output_q[1] if output_q else None,
            'qparams_differ': differ,
            'cumulative_mean_lsb': a['cum_sum'] / max(a['count'], 1), 'cumulative_max_lsb': a['cum_max'],
            'cumulative_fraction_ge1_lsb': a['cum_ge1'] / max(a['count'], 1),
            'local_mean_lsb': a['loc_sum'] / a['loc_count'] if a['loc_count'] else None,
            'local_max_lsb': a['loc_max'] if a['loc_count'] else None,
            'local_fraction_ge1_lsb': a['loc_ge1'] / a['loc_count'] if a['loc_count'] else None,
            'input_off_grid_mean_lsb': a['off_sum'] / a['loc_count'] if a['loc_count'] else None,
            'input_off_grid_max_lsb': a['off_max'] if a['loc_count'] else None,
        }
        if type(int8_module).__name__ == 'Linear' and name in input_scales:
            row.update(_weight_report(fake_module, int8_module, input_scales[name], output_q[0]))
        stages.append(row)

    for label in (0, 1):
        for key in ('fake', 'int8'):
            decision[f'margin_{key}_label{label}'] = margin[label][key] / margin[label]['rows'] if margin[label]['rows'] else None
    return {'rows': rows, 'stages': stages, 'decision': decision}


STAGE_COLUMNS = ['stage', 'type', 'fake_scale', 'fake_zero_point', 'int8_scale', 'int8_zero_point', 'qparams_differ', 'local_mean_lsb', 'local_max_lsb',
                 'local_fraction_ge1_lsb', 'cumulative_mean_lsb', 'cumulative_max_lsb', 'cumulative_fraction_ge1_lsb', 'input_off_grid_mean_lsb',
                 'input_off_grid_max_lsb', 'weight_scale_int8', 'weight_scale_fake_over_int8', 'weight_max_diff_lsb', 'weight_codes_differ_fraction', 'weight_max_abs',
                 'weight_zero_fraction', 'weight_saturated_fraction', 'requant_scale', 'bias_over_int32']


def write_conversion_csv(report, path):
    """One row per stage (the columns of STAGE_COLUMNS; empty where a column does not apply to the stage)."""
    with open(path, 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=STAGE_COLUMNS, extrasaction='ignore')
        writer.writeheader()
        for row in report['stages']:
            writer.writerow({key: ('' if row.get(key) is None else row[key]) for key in STAGE_COLUMNS})


def format_conversion_report(report):
    """The lines that autogluon_to_pytorch_qat.py --diagnose_conversion prints (and that stay in the execution log)."""
    def q(scale, zero_point):
        return ' ' * 17 if scale is None else f'{scale:.5f} / {zero_point:3d}'

    def f(value, template, width):
        return ' ' * width if value is None else template.format(value)

    lines = [f"Conversion diagnostic on {report['rows']} test rows: |INT8 - fake-quantized| per stage, in LSB (one quantization step of the INT8 output)",
             'stage                 type      fake scale/zp      INT8 scale/zp      local: mean    max  >=1LSB | cumulative: mean    max  >=1LSB | input off grid']
    for r in report['stages']:
        lines.append(f"{r['stage']:21} {r['type']:9} {q(r['fake_scale'], r['fake_zero_point'])}  {q(r['int8_scale'], r['int8_zero_point'])}  "
                     f"{f(r['local_mean_lsb'], '{:11.3f}', 11)} {f(r['local_max_lsb'], '{:6.1f}', 6)} {f(r['local_fraction_ge1_lsb'], '{:7.2%}', 7)} | "
                     f"{r['cumulative_mean_lsb']:16.3f} {r['cumulative_max_lsb']:6.1f} {r['cumulative_fraction_ge1_lsb']:7.2%} | "
                     f"{f(r['input_off_grid_mean_lsb'], '{:.3f}', 5)}" + ('   <-- different quantization parameters' if r['qparams_differ'] else ''))
    lines.append('Linear layers: INT8 weight scale, the scale the fake-quantized model rounds the weights with (as a ratio to the INT8 one), largest |W|, weights '
                 'at code 0, weights at the int8 limit, requantization multiplier (input scale * weight scale / output scale), |bias| / (input scale * weight '
                 'scale) / 2**31, and how far the INT8 weights are from the fake-quantized ones')
    for r in report['stages']:
        if 'weight_scale_int8' in r:
            lines.append(f"{r['stage']:21} scale {r['weight_scale_int8']:.6g} (fake/INT8 {r['weight_scale_fake_over_int8']:.5f})   max|W| {r['weight_max_abs']:.4g}   "
                         f"code 0: {r['weight_zero_fraction']:.2%}   "
                         f"saturated: {r['weight_saturated_fraction']:.2%}   multiplier {r['requant_scale']:.4g}   bias/int32 {r['bias_over_int32']:.3g}   "
                         f"weights >= 0.5 LSB from the fake-quantized ones: {r['weight_codes_differ_fraction']:.2%} (largest {r['weight_max_diff_lsb']:.3g} LSB)"
                         + ('   <-- the bias does not fit in int32' if r['bias_over_int32'] >= 1 else ''))
    d = report['decision']
    if d['rows']:
        lines.append(f"Logits: mean margin logit(attack) - logit(normal): normal rows fake {d['margin_fake_label0']:+.3f} / INT8 {d['margin_int8_label0']:+.3f}; "
                     f"attack rows fake {d['margin_fake_label1']:+.3f} / INT8 {d['margin_int8_label1']:+.3f}")
        lines.append(f"Decisions: fake-quantized and INT8 agree on {d['agree'] / d['rows']:.2%} of the rows; fake attack -> INT8 normal {d['fake_attack_int8_normal']}, "
                     f"fake normal -> INT8 attack {d['fake_normal_int8_attack']}; accuracy fake {d['fake_correct'] / d['rows']:.2%}, INT8 {d['int8_correct'] / d['rows']:.2%}")
    return lines
