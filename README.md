# Score-based density estimation: 2D Gaussian mixture test case

A toy setup for testing score networks. Samples come from a mixture of 4 Gaussians in 2D with
unequal weights (0.45, 0.30, 0.17, 0.08) and rotated covariances. The exact density $p(x)$ and score
$\nabla_x \log p(x)$ are known analytically, so a learned score can be compared against ground truth.

## Files

| File | Contents |
|---|---|
| `gmm2d.py` | Mixture definition, sampling, exact $\log p$ and score, and tools for evaluating a score network on a grid |
| `gmm_score_2d.ipynb` | Plots of the samples, $\log p$ and the exact score field |
| `simulate.ipynb` | Runs the 50k-sample simulation in memory and trains an example score network with denoising score matching |

## Quick start

```python
import gmm2d

mix = gmm2d.default_mixture()
X, labels = gmm2d.sample(mix, 50_000, seed=42)
logp, score = gmm2d.logp_and_score(mix, X)
```

Evaluating a score network (any callable on numpy arrays, or a `torch.nn.Module`):

```python
res = gmm2d.eval_on_grid(net, mix, lim=5.5, n=100)
print(gmm2d.score_metrics(res))   # fisher, mse, rel_err, cos_sim
gmm2d.plot_score_comparison(res)
```

From the command line, `python gmm2d.py --n 50000 --seed 42 --out gmm2d_sim.npz` saves a simulation to disk.

## Notes on the metrics

- `fisher` is a grid estimate of the Fisher divergence $`\int p(x)\, |s_\theta - s|^2 \, dx`$. It is the most reliable of the four.
- `mse` weights every grid point equally, so it is dominated by empty regions far from the data.
- `rel_err` divides by $|s|$, which goes to zero at the mode centres, so it is inflated there.
- `cos_sim` measures how well the arrow directions agree; 1 means identical.

A network trained at noise level $\sigma$ learns the score of the noisy density. To measure training
quality, compare against `gmm2d.noised_mixture(mix, sigma)`; comparing against the clean `mix` includes
an unavoidable error from the noise (about 0.54 in `fisher` at $\sigma = 0.3$).

## Loss function

Denoising score matching with noise $\tilde x = x + \sigma\varepsilon$ and the $\sigma^2$ weighting:

```math
L(\theta) = \mathbb{E}\, \big\| \sigma\, s_\theta(x + \sigma\varepsilon) + \varepsilon \big\|^2
```

The minimum achievable loss is $`d - \sigma^2 \, \mathbb{E}|s_\sigma|^2`$, about 1.62 for this mixture at $\sigma = 0.3$.

References:
- P. Vincent, "A Connection Between Score Matching and Denoising Autoencoders," *Neural Computation* 23(7), 1661–1674, 2011.
- A. Hyvärinen, "Estimation of Non-Normalized Statistical Models by Score Matching," *JMLR* 6, 695–709, 2005.
- Y. Song and S. Ermon, "Generative Modeling by Estimating Gradients of the Data Distribution," *NeurIPS* 2019.

## Requirements

`pip install -r requirements.txt`. `torch` is only needed for the training example. The example
in `simulate.ipynb` moves the network to the GPU with `.cuda()`; remove those calls to run on CPU.
