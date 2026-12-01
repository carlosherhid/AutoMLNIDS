"""Input transformations compared against the near-zero rescaling (see apply_preprocessing)."""
import numpy as np
from sklearn.preprocessing import QuantileTransformer, StandardScaler

LOG_MINMAX_EPS = 1e-9
NEAR_ZERO_THRESHOLD = 1e-6      # |x| below this is "near zero" for the rescaling of Experiment 4
CLIP_PERCENTILE = 99.0          # of the training values of each column, for 'pclip99' (chosen on the validation split before training any model)


def rescale_near_zero(values, factor, threshold=NEAR_ZERO_THRESHOLD):
    """The near-zero rescaling of Experiment 4, in one place: every value with |x| < threshold is multiplied by `factor`, the rest is kept.
    `values` is a DataFrame (returned as a DataFrame, columns and index kept) or an array of any shape (returned as an array); dtype
    float64 stays float64 and NaN stays NaN. The threshold is applied to the values as they are in the CSVs (Min-Max in [0, 1], see dataset_creator.py)."""
    if hasattr(values, 'where'):
        return values.where(values.abs() >= threshold, values * factor)
    values = np.asarray(values)
    return np.where(np.abs(values) < threshold, values * factor, values)


def apply_preprocessing(train_data, test_data, val_data, method):
    """Alternative input transformations to compare against --scale_close_to_zero.

    The CSVs are already Min-Max normalized to [0, 1] (dataset_creator.py), which squeezes
    heavy-tailed features into a tiny range near zero. Each method below spreads those
    values out in a different way; statistics are fitted on the training split only.
      standard : z-score (StandardScaler)
      logminmax: log10(x + eps) mapped back to [0, 1] (eps = 1e-9), a stateless log scaling
      quantile : QuantileTransformer to a uniform [0, 1] distribution (rank-based)
      pclip99  : each column divided by its 99th percentile in the training split and clipped to 1, one scale per feature; a column whose
                 percentile is 0 is left as it is
    'none' leaves the data untouched."""
    if method == 'none':
        return train_data, test_data, val_data

    feature_columns = [c for c in train_data.columns if c not in ('ID', 'Label')]

    if method == 'logminmax':
        low = np.log10(LOG_MINMAX_EPS)

        def transform(values):
            return (np.log10(np.clip(values, 0, None) + LOG_MINMAX_EPS) - low) / (-low)
    elif method == 'pclip99':
        top = np.percentile(train_data[feature_columns].values.astype(np.float64), CLIP_PERCENTILE, axis=0)
        top[top <= 0] = 1.0

        def transform(values):
            return np.minimum(values / top, 1.0)
    elif method in ('standard', 'quantile'):
        transformer = StandardScaler() if method == 'standard' else QuantileTransformer(
            n_quantiles=1000, output_distribution='uniform', subsample=100_000, random_state=0)
        transformer.fit(train_data[feature_columns].values)
        transform = transformer.transform
    else:
        raise ValueError(f'Unknown preprocessing method: {method}')

    processed = []
    for data in (train_data, test_data, val_data):
        data = data.copy()
        data[feature_columns] = transform(data[feature_columns].values.astype(np.float64))
        processed.append(data)
    return tuple(processed)
