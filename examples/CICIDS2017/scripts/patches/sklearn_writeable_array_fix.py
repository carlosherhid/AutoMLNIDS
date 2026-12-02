"""
Workaround for a 'Classification metrics can't handle a mix of unknown and binary targets' crash during AutoGluon's NN_TORCH hyperparameter
search (seen with AutoGluon 1.0.0 and 1.6.2, with both the ray-tune and the custom-hpo-logic backends).

Cause: scikit-learn's `type_of_target()` calls `check_array()` internally, which raises `ValueError: cannot set WRITEABLE flag to True of this
array` on some arrays; `type_of_target()` swallows that error, falls back to `dtype=object` and returns "unknown" instead of "binary". Under
pandas 2.x Copy-on-Write, a Series taken from a DataFrame column can report `writeable=True` when it is checked and turn into a protected read-only
view of the same block moments later (for example when AutoGluon holds its own reference), so the flag is a snapshot, not a guarantee.

What the patch does:
  * `_check_targets` of `sklearn.metrics._classification` is wrapped so that `y_true` and `y_pred` are always copied into fresh writeable numpy
    arrays (`_make_writeable`). Copying only when the flag reads False is not enough, for the reason above.
  * `type_of_target`, as imported into the namespace of that module, is wrapped (Python resolves globals at call time, so patching the module
    attribute also intercepts the calls made by the original `_check_targets` and `accuracy_score`). Whenever it is about to return "unknown" or
    raise, it prints to stderr the input's python type, numpy dtype, shape, writeable flag, a sample of values and the exception that
    `check_array` raises when it is called on the same object. Read the job's .err file for the lines that start with
    "[sklearn_writeable_array_fix]".

Usage: `import patches.sklearn_writeable_array_fix` (or add scripts/patches to sys.path first) near the top of any script that calls into
AutoGluon's scoring - currently only automl_model_search.py exercises the affected code path (HPO tuning). Safe to import multiple times
(idempotent).
"""
import sys

import numpy as np
import pandas as pd
import sklearn.metrics._classification as _classification_mod

_PATCHED_MARKER = "_writeable_array_fix_applied"


def _make_writeable(y):
    """Always return a real copy, whatever the array's current writeable flag says (see the module docstring: the flag is unreliable under pandas
    Copy-on-Write)."""
    if isinstance(y, (pd.Series, pd.Index)):
        return y.to_numpy(copy=True)
    try:
        return np.array(y, copy=True)
    except Exception:
        return y


def _describe(y):
    info = {"python_type": type(y).__name__}
    if isinstance(y, pd.Series):
        info["pandas_dtype"] = str(y.dtype)
    try:
        arr = np.asarray(y)
        info["dtype"] = str(arr.dtype)
        info["shape"] = arr.shape
        info["writeable"] = bool(arr.flags.writeable) if hasattr(arr, "flags") else None
        flat = arr.reshape(-1)
        head = flat[:10].tolist()
        info["sample"] = head
        info["sample_python_types"] = sorted({type(v).__name__ for v in flat[:50].tolist()})
        info["n_none_or_nan_in_sample"] = sum(
            1 for v in flat[:200].tolist()
            if v is None or (isinstance(v, float) and v != v)
        )
    except Exception as e:
        info["describe_error"] = repr(e)
    return info


def _probe_check_array(y):
    """Re-run sklearn's own internal check_array() call standalone to surface the
    exact exception type_of_target() silently swallows. Tries both the old
    (force_all_finite) and new (ensure_all_finite) kwarg names since this project
    has hit sklearn version differences before."""
    from sklearn.utils import check_array
    common_kwargs = dict(dtype=None, ensure_2d=False, ensure_min_samples=0)
    for finite_kwarg in ("ensure_all_finite", "force_all_finite"):
        try:
            check_array(y, **common_kwargs, **{finite_kwarg: False})
            return None  # succeeded - the real crash's check_array call differs from this one
        except TypeError:
            continue  # wrong kwarg name for this sklearn version, try the other
        except Exception as e:
            return e
    try:
        check_array(y, **common_kwargs)
        return None
    except Exception as e:
        return e


def _dump_diagnostic(tag, y, exc=None):
    print(f"[sklearn_writeable_array_fix] type_of_target({tag!r}) -> 'unknown' | "
          f"info={_describe(y)}"
          + (f" | internal_exc={exc!r}" if exc is not None else ""),
          file=sys.stderr, flush=True)
    probe_exc = _probe_check_array(y)
    if probe_exc is None:
        print(f"[sklearn_writeable_array_fix] standalone check_array({tag!r}) "
              f"succeeded - could not reproduce the internal failure directly",
              file=sys.stderr, flush=True)
    else:
        print(f"[sklearn_writeable_array_fix] standalone check_array({tag!r}) "
              f"RAISED: {probe_exc!r}", file=sys.stderr, flush=True)


if not getattr(_classification_mod, _PATCHED_MARKER, False):
    _orig_check_targets = _classification_mod._check_targets
    _orig_type_of_target = _classification_mod.type_of_target

    def _patched_check_targets(y_true, y_pred):
        return _orig_check_targets(_make_writeable(y_true), _make_writeable(y_pred))

    def _diagnostic_type_of_target(*args, **kwargs):
        tag = kwargs.get("input_name") or "y"
        y = args[0] if args else kwargs.get("y")
        try:
            result = _orig_type_of_target(*args, **kwargs)
        except Exception as e:
            _dump_diagnostic(tag, y, exc=e)
            raise
        if result == "unknown":
            _dump_diagnostic(tag, y)
        return result

    _classification_mod._check_targets = _patched_check_targets
    _classification_mod.type_of_target = _diagnostic_type_of_target
    setattr(_classification_mod, _PATCHED_MARKER, True)
