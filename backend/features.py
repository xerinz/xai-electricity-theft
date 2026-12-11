import numpy as np

FEAT_NAMES = ["cv", "min_ratio", "max_ratio", "median_ratio", "mom_min", "mom_mean",
              "mom_abs_max", "last3_vs_prev9", "near_zero_months", "trend_rel", "last_vs_mean"]


def make_features_sf(w):
    eps = 1e-6
    mean, std = w.mean(), w.std()
    mom = np.clip(np.diff(w) / (w[:-1] + eps), -1, 5)
    x = np.arange(len(w))
    return [
        std/(mean+eps), w.min()/(mean+eps), w.max()/(mean+eps), np.median(w)/(mean+eps),
        mom.min(), mom.mean(), np.abs(mom).max(),
        w[-3:].mean()/(w[:-3].mean()+eps),
        (w < 0.1*(mean+eps)).sum(),
        np.polyfit(x, w, 1)[0]/(mean+eps),
        w[-1]/(mean+eps),
    ]
