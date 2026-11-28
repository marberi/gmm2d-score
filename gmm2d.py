"""2D Gaussian mixture toy model: sampling, exact log p and score.

Usage
-----
    import gmm2d
    mix = gmm2d.default_mixture()
    X, labels = gmm2d.sample(mix, 50_000, seed=42)
    logp, score = gmm2d.logp_and_score(mix, X)

    # Evaluate a score network (callable or torch.nn.Module) on a grid
    res = gmm2d.eval_on_grid(net, mix, lim=(-5.5, 5.5), n=100)
    print(gmm2d.score_metrics(res))
    gmm2d.plot_score_comparison(res)

Command line:
    python gmm2d.py --n 50000 --seed 42 --out gmm2d_sim.npz
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class GaussianMixture:
    weights: np.ndarray  # (K,)
    means: np.ndarray    # (K, D)
    covs: np.ndarray     # (K, D, D)

    def __post_init__(self):
        self.weights = np.asarray(self.weights, dtype=float)
        self.weights = self.weights / self.weights.sum()
        self.means = np.asarray(self.means, dtype=float)
        self.covs = np.asarray(self.covs, dtype=float)
        self.precs = np.linalg.inv(self.covs)
        self.logdets = np.linalg.slogdet(self.covs)[1]
        self.chol = np.linalg.cholesky(self.covs)

    @property
    def K(self):
        return len(self.weights)

    @property
    def D(self):
        return self.means.shape[1]


def rot_cov(sx, sy, theta):
    """2D covariance with std devs (sx, sy) rotated by angle theta."""
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    return R @ np.diag([sx**2, sy**2]) @ R.T


def default_mixture():
    """4 Gaussians with unequal amplitudes and rotated covariances."""
    weights = [0.45, 0.30, 0.17, 0.08]
    means = [
        [-2.5, -1.5],
        [2.0, -2.0],
        [1.5, 2.5],
        [-2.0, 2.5],
    ]
    covs = [
        rot_cov(1.0, 0.5, np.pi / 6),
        rot_cov(0.7, 0.7, 0.0),
        rot_cov(1.2, 0.4, -np.pi / 4),
        rot_cov(0.5, 0.3, np.pi / 3),
    ]
    return GaussianMixture(weights, means, covs)


def noised_mixture(mix, sigma):
    """Mixture convolved with N(0, sigma^2 I): the density a denoising score
    matching network trained at noise level sigma actually learns."""
    covs = mix.covs + sigma**2 * np.eye(mix.D)[None]
    return GaussianMixture(mix.weights, mix.means, covs)


def sample(mix, n, seed=None):
    """Draw n samples. Returns X (n, D) and component labels (n,)."""
    rng = np.random.default_rng(seed)
    labels = rng.choice(mix.K, size=n, p=mix.weights)
    z = rng.standard_normal((n, mix.D))
    X = mix.means[labels] + np.einsum('nij,nj->ni', mix.chol[labels], z)
    return X, labels


def logp_and_score(mix, x):
    """Exact log p(x) (n,) and score grad_x log p(x) (n, D)."""
    x = np.atleast_2d(x)
    diff = x[:, None, :] - mix.means[None, :, :]               # (n, K, D)
    sol = np.einsum('kij,nkj->nki', mix.precs, diff)           # Sigma_k^{-1}(x - mu_k)
    maha = np.sum(diff * sol, axis=-1)                         # (n, K)
    log_comp = (np.log(mix.weights)
                - 0.5 * (maha + mix.logdets + mix.D * np.log(2 * np.pi)))
    m = log_comp.max(axis=1, keepdims=True)
    logp = (m + np.log(np.exp(log_comp - m).sum(axis=1, keepdims=True)))[:, 0]
    resp = np.exp(log_comp - logp[:, None])                    # responsibilities
    score = -np.einsum('nk,nki->ni', resp, sol)
    return logp, score


# ---------------------------------------------------------------------------
# Evaluating a score network on a grid
# ---------------------------------------------------------------------------

def make_grid(lim=(-5.5, 5.5), n=100):
    """Square grid. Returns GX, GY (n, n) and points (n*n, 2).

    lim is (lo, hi) or a single number L meaning (-L, L).
    """
    n = int(n)
    if np.ndim(lim) == 0:
        lim = (-float(lim), float(lim))
    if len(lim) != 2:
        raise ValueError(f'lim must be (lo, hi) or a single number, got {lim!r}')
    g = np.linspace(lim[0], lim[1], n)
    GX, GY = np.meshgrid(g, g)
    return GX, GY, np.column_stack([GX.ravel(), GY.ravel()])


def _to_numpy(a):
    if hasattr(a, 'detach'):  # torch tensor
        return a.detach().cpu().numpy()
    return np.asarray(a)


def eval_score_fn(score_fn, points, batch_size=10_000):
    """Evaluate a score model on points (M, 2) in batches -> (M, 2) numpy.

    score_fn can be:
      - any callable taking a numpy array (B, 2) and returning (B, 2)
        (numpy, torch or jax output are all fine), or
      - a torch.nn.Module; inputs are converted to a tensor on the module's
        device/dtype and evaluated under no_grad.
    For noise/time-conditional networks wrap them, e.g.
        lambda x: net(x, sigma)
    """
    points = np.asarray(points)
    batch_size = int(batch_size)
    is_torch_module = hasattr(score_fn, 'parameters') and hasattr(score_fn, 'eval')
    if is_torch_module:
        import torch
        p0 = next(score_fn.parameters(), None)
        device = p0.device if p0 is not None else 'cpu'
        dtype = p0.dtype if p0 is not None else torch.float32

    out = []
    for i in range(0, len(points), batch_size):
        xb = points[i:i + batch_size]
        if is_torch_module:
            with torch.no_grad():
                yb = score_fn(torch.as_tensor(xb, device=device, dtype=dtype))
        else:
            yb = score_fn(xb)
        out.append(_to_numpy(yb).reshape(len(xb), -1))
    return np.concatenate(out, axis=0)


def eval_on_grid(score_fn, mix, lim=(-5.5, 5.5), n=100, batch_size=10_000):
    """Evaluate a score model and the exact score/log p on a grid.

    Returns a dict with GX, GY (n, n), points (n*n, 2), logp (n, n),
    score_true (n*n, 2), score_pred (n*n, 2).
    """
    n = int(n)
    GX, GY, pts = make_grid(lim, n)
    logp, s_true = logp_and_score(mix, pts)
    s_pred = eval_score_fn(score_fn, pts, batch_size=batch_size)
    return dict(GX=GX, GY=GY, points=pts, logp=logp.reshape(n, n),
                score_true=s_true, score_pred=s_pred)


def score_metrics(res):
    """Error metrics for the output of eval_on_grid.

    fisher      : grid estimate of the Fisher divergence
                  int p(x) |s_pred - s_true|^2 dx  (p normalised on the grid)
    mse         : unweighted mean |s_pred - s_true|^2 over the grid
    rel_err     : p-weighted mean of |s_pred - s_true| / |s_true|
    cos_sim     : p-weighted mean cosine similarity of the directions
    """
    d = res['score_pred'] - res['score_true']
    err2 = np.sum(d**2, axis=1)
    p = np.exp(res['logp'].ravel() - res['logp'].max())
    w = p / p.sum()
    nt = np.linalg.norm(res['score_true'], axis=1)
    npred = np.linalg.norm(res['score_pred'], axis=1)
    tiny = 1e-12
    cos = np.sum(res['score_pred'] * res['score_true'], axis=1) / (nt * npred + tiny)
    return dict(
        fisher=float(np.sum(w * err2)),
        mse=float(err2.mean()),
        rel_err=float(np.sum(w * np.sqrt(err2) / (nt + tiny))),
        cos_sim=float(np.sum(w * cos)),
    )


def plot_score_comparison(res, n_arrows=25, logp_floor=-20, axes=None):
    """True vs predicted score field (unit arrows) and p-weighted error map."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    GX, GY, logp = res['GX'], res['GY'], res['logp']
    n = GX.shape[0]
    step = max(1, n // n_arrows)
    sl = (slice(None, None, step), slice(None, None, step))
    levels = np.linspace(max(logp.min(), logp_floor), logp.max(), 15)

    if axes is None:
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)
    else:
        fig = axes[0].figure

    for ax, key, title in [(axes[0], 'score_true', 'True score'),
                           (axes[1], 'score_pred', 'Network score')]:
        S = res[key].reshape(n, n, 2)
        U, V = S[..., 0][sl], S[..., 1][sl]
        mag = np.hypot(U, V) + 1e-12
        ax.contour(GX, GY, logp, levels=levels, colors='0.6', linewidths=0.6)
        q = ax.quiver(GX[sl], GY[sl], U / mag, V / mag, mag, cmap='plasma',
                      norm=LogNorm(), angles='xy', pivot='mid')
        fig.colorbar(q, ax=ax, label=r'$|s(x)|$')
        ax.set_title(title)

    err = np.linalg.norm(res['score_pred'] - res['score_true'], axis=1).reshape(n, n) + 1e-12
    ax = axes[2]
    pc = ax.pcolormesh(GX, GY, err, cmap='viridis', norm=LogNorm(), shading='auto')
    ax.contour(GX, GY, logp, levels=levels, colors='w', linewidths=0.5)
    fig.colorbar(pc, ax=ax, label=r'$|s_\theta - s|$')
    m = score_metrics(res)
    ax.set_title(f"Error  (Fisher={m['fisher']:.3g}, cos={m['cos_sim']:.3f})")

    for ax in axes:
        ax.set_aspect('equal')
        ax.set_xlabel('$x_1$'); ax.set_ylabel('$x_2$')
    return fig, axes


def simulate(n=50_000, seed=42, mix=None):
    """Full simulation: samples plus ground-truth log p and score."""
    mix = default_mixture() if mix is None else mix
    X, labels = sample(mix, n, seed=seed)
    logp, score = logp_and_score(mix, X)
    return dict(X=X, labels=labels, logp=logp, score=score,
                weights=mix.weights, means=mix.means, covs=mix.covs,
                seed=seed)


def save(path, sim):
    np.savez(path, **sim)


def load(path):
    """Load a saved simulation. Returns (sim dict, GaussianMixture)."""
    with np.load(path) as f:
        sim = {k: f[k] for k in f.files}
    mix = GaussianMixture(sim['weights'], sim['means'], sim['covs'])
    return sim, mix


if __name__ == '__main__':
    import argparse

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--n', type=int, default=50_000)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', default='gmm2d_sim.npz')
    args = p.parse_args()

    sim = simulate(args.n, args.seed)
    save(args.out, sim)
    print(f'saved {args.n} samples to {args.out}')
