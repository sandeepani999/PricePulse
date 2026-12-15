import numpy as np
from scipy import stats

def ape(y, p): return np.abs(np.exp(y) - np.exp(p)) / np.exp(y) * 100
def ae(y, p):  return np.abs(np.exp(y) - np.exp(p))

def dm_test(loss_a, loss_b, horizon):
    """Diebold-Mariano (1995) test, as originally specified: rectangular weights on
    autocovariances up to lag h-1 (the MA(h-1) structure of h-step forecast errors),
    with the Harvey-Leybourne-Newbold (1997) small-sample correction and t(n-1) p-values.
    Negative t means loss_a < loss_b (model A better)."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float); n = len(d); c = d - d.mean()
    gam = [c @ c / n] + [(c[k:] @ c[:-k]) / n for k in range(1, horizon)]
    var = gam[0] + 2 * sum(gam[1:])
    if var <= 0:                       # rare; fall back to the lag-0 variance
        var = gam[0]
    t = d.mean() / np.sqrt(var / n)
    t *= np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    return t, 2 * (1 - stats.t.cdf(abs(t), df=n - 1))

def dm_test_bartlett(loss_a, loss_b, lag):
    """Robustness check only: Newey-West (Bartlett) variance with a chosen lag.
    NOTE: with lag = h-1 = 1 the Bartlett kernel gives the lag-1 autocovariance weight 0.5,
    which understates the variance of an MA(1) loss differential. Use dm_test as primary."""
    d = np.asarray(loss_a) - np.asarray(loss_b); n = len(d); c = d - d.mean()
    var = c @ c / n
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * (c[k:] @ c[:-k]) / n
    t = d.mean() / np.sqrt(var / n)
    return t, 2 * (1 - stats.t.cdf(abs(t), df=n - 1))

def holm(pvals):
    """Holm-Bonferroni adjusted p-values (family-wise error control)."""
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); running = 0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i]); adj[i] = min(1, running)
    return adj
