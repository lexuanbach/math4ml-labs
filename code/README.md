# Computational examples

Public companion repository: [https://github.com/lexuanbach/math4ml-labs](https://github.com/lexuanbach/math4ml-labs).

Run scripts from the project root with Python 3, NumPy, Matplotlib, and the LaTeX figure-rendering tools documented in the root README. Each chapter script writes a numerical evidence record to `build/results/` and original plot assets to `book/figures/`.

- `ch01_learning.py`: rental predictions, MSE, finite grid search, and unit conversion.
- `ch15_logic.py`: exhaustive finite truth-table and quantifier checks.
- `ch02_geometry.py`: projections, norms, similarity, and scaling.
- `ch03_systems.py`: QR least squares and nearly dependent columns.
- `ch04_spectral.py`: eigenpairs, image reconstruction, SVD errors, and pseudoinverse sensitivity.
- `ch05_calculus.py`: derivatives, scalar gradient steps, quadrature, Taylor bounds, and finite-difference error.

- `ch06_gradients.py`: partial derivatives, Jacobians, Hessians, an explicit backward pass, and gradient diagnostics.

- `ch07_optimization.py`: exact descent recurrences, backtracking, conditioning, sampled batches, penalties, and projections.

- `ch08_probability.py`: conditional probabilities, distributions, moments, covariance, Gaussian transformations, repeated sampling, and exact finite-batch variance.

- `ch10_inference.py`: estimation risk, likelihood and posterior calculations, exact/seeded interval coverage, bootstrap enumeration, and selection optimism.

- `ch11_regression.py`: OLS uncertainty, polynomial features, ridge solvers, lasso optimality, residual diagnostics, and a complete synthetic evaluation pipeline.

- `ch16_time_series.py`: Markov transitions and absorption, stationary moments and averaging, autoregression, forecast coverage, and chronological evaluation.

- `ch12_classification.py`: stable logistic/softmax losses, analytic derivative checks, finite information identities, classification metrics, and a separate-sample calibration experiment.

- `ch13_unsupervised.py`: centered PCA and reconstruction, scaling, k-means fixed points and restarts, Gaussian-mixture EM, and independent density evaluation.

- `ch14_neural_networks.py`: checked dense-network backpropagation, initialization and symmetry examples, and an independently evaluated nonlinear classification capstone with strong baselines.

The script ID is a stable source identifier, not necessarily the printed chapter number. Randomized checks and simulations use fixed seeds; finite examples and many algebraic checks are deterministic. Numerical experiments illustrate identities and check examples; general claims are proved in the manuscript or explicitly identified as cited results stated without proof.

- `appendix_numpy.py`: executable Appendix B examples, including shapes, broadcasting, copies, solvers, training transformations, stable losses, and finite-difference checks. Writes `build/results/appendix-numpy.json` without generating figures.

All chapter scripts import the local `lab_support.py`; keep it beside the scripts. Each saved record includes Python/platform, installed NumPy/Matplotlib versions, the observed random-generator type when NumPy is loaded, floating-point conventions, and SHA-256 hashes of the script and helper. A seed identifies a run only together with its generator, code and draw order. These fields document the environment; they do not promise bit-for-bit equality across platforms.

Run `python3 scripts/verify_labs.py` from the repository root for all 15 chapter labs and 27 targeted regression checks. See the [root README](../README.md) for setup and chapter-order lab instructions.

Plot text and mathematical labels use the manuscript’s Latin Modern fonts via `configure_plot_fonts()` in `lab_support.py`. Install `latex`, `dvipng` and the `lmodern`, `amsmath`, `amssymb`, `type1cm`, and `type1ec` TeX packages before generating figures.

- `mdp.py`: Chapter 12’s battery MDP, exact policy evaluation, Bellman action values, value iteration with a residual certificate, and the two MDP exercise calculations. NumPy only; writes `build/results/mdp.json`.

`universal_approximation.py` constructs the Chapter 15 ReLU interpolants and checks the exact square-function errors, general uneven-knot interpolation, the sharp affine bound, and ramp integrals. It writes `build/results/universal_approximation.json` and the `approximation.pdf`/`.png` figure, using `lab_support.py` for the textbook's Latin Modern fonts.

`logic_foundations.py` supplements Chapter 2 with a fully parenthesized propositional parser, recursive Boolean and finite first-order semantics, capture and countermodel checks, and a fuzzy rule calculation with boundary tests. It writes `build/results/logic_foundations.json` and `book/figures/ch15/fuzzy-membership.pdf`/`.png`, using the textbook's plot fonts.

`bayesian_networks.py` supplements Chapter 10 with sequential Bayesian updating, a finite factor engine, exact enumeration, variable elimination, conditional-independence checks, impossible-evidence handling, and beta learning of a CPT row. It writes `build/results/bayesian_networks.json` and the `bayesian-network.pdf`/`.png` figure using the book fonts.

`learning_theory.py` supplements Chapter 10 with threshold/interval label patterns, exact enumeration of 5,460 training samples, realizable and agnostic PAC sample budgets, neighborhood occupancy, rational distance moments, and seeded distance simulations. It writes `build/results/learning_theory.json` and matching-font `shattering` and `dimensionality` figures. These checks illustrate finite examples, not the general VC theorem.

`audit_geometry.py` generates the logic parse tree, response-space projection and eigenvector diagrams. It also checks the added SVD, Cholesky, stationary-distribution, Newton and QR examples. Run it from the repository root. Results are saved in `build/results/audit_geometry.json`.
