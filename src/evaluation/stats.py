import numpy as np
from scipy import stats

def ape(y, p): return np.abs(np.exp(y) - np.exp(p)) / np.exp(y) * 100
def ae(y, p):  return np.abs(np.exp(y) - np.exp(p))

def dm_test(loss_a, loss_b, lag):
    """Diebold-Mariano test on the loss differential, Newey-West (Bartlett) variance.
    For forecasts made every week at horizon h weeks, optimal errors are MA(h-1),
    so lag = h-1 is the textbook choice; larger lags are reported as a robustness check."""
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
