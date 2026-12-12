import numpy as np

BASE_NAMES = ["cv", "min_ratio", "max_ratio", "median_ratio", "mom_min", "mom_mean",
              "mom_abs_max", "last3_vs_prev9", "near_zero_months", "trend_rel", "last_vs_mean"]
PEER_NAMES = ["vs_peer_level", "vs_peer_last3", "drop_minus_peer_drop", "peer_corr", "peer_gap"]
FEATURE_NAMES = BASE_NAMES + PEER_NAMES

def make_features_sf(w):
    eps = 1e-6
    mean, std = w.mean(), w.std()
    mom = np.clip(np.diff(w) / (w[:-1] + eps), -1, 5)
    x = np.arange(len(w))
    return [
        std / (mean + eps), w.min() / (mean + eps), w.max() / (mean + eps), np.median(w) / (mean + eps),
        mom.min(), mom.mean(), np.abs(mom).max(),
        w[-3:].mean() / (w[:-3].mean() + eps),
        (w < 0.1 * (mean + eps)).sum(),
        np.polyfit(x, w, 1)[0] / (mean + eps),
        w[-1] / (mean + eps),
    ]

def group_of(w, edges):
    return 0 if w.mean() <= 0.5 else 1 + int(np.digitize(w.mean(), edges))

def peer_feats(w, peer_ref, edges):
    eps = 1e-6
    pr = peer_ref[group_of(w, edges)]
    pm, l3, p3 = pr.mean(), w[-3:].mean(), pr[-3:].mean()
    c = np.corrcoef(w, pr)[0, 1] if w.std() > 0 and pr.std() > 0 else 0.0
    f = [w.mean() / (pm + eps),
         l3 / (p3 + eps),
         l3 / (w[:-3].mean() + eps) - p3 / (pr[:-3].mean() + eps),
         c,
         np.abs(w - pr).mean() / (pm + eps)]
    return list(np.clip(f, -10, 10))

def make_all_features(w, peer_ref, edges):
    return make_features_sf(w) + peer_feats(w, peer_ref, edges)
