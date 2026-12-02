# Mathematics for Machine Learning — code and labs

Companion computational materials for *Mathematics for Machine Learning: An Undergraduate Introduction*. Includes 15 chapter labs, their student instructions, the executable NumPy appendix, and numerical regression checks. All observations and examples are generated locally; no data download or account is required.

## Setup

The release was tested with Python 3.14.6, NumPy 2.4.6 and Matplotlib 3.10.9. Use Python 3.14 to reproduce that environment.

```sh
git clone https://github.com/lexuanbach/math4ml-labs.git
cd math4ml-labs
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 code/ch01_learning.py
```

On Windows use `.venv\Scripts\activate` to activate the environment. GitHub's **Code → Download ZIP** is an alternative to cloning; extract it and open a terminal in the folder containing `code/` and `requirements.txt`.

## Plot fonts

Figures use LaTeX with T1 encoding and `lmodern`, matching the textbook's Latin Modern text and mathematics. Install a TeX distribution (for example, MacTeX, TeX Live, or MiKTeX) with `latex` and `dvipng` on PATH and the `lmodern`, `amsmath`, `amssymb`, `type1cm`, and `type1ec` packages. The latter is supplied by CM-Super. Matplotlib invokes these tools for figure text, including PNG exports. The scripts report missing tools instead of silently substituting another font. The first run is slower while labels are cached.

`code/lab_support.py` defines the shared font settings; chapter-specific plot sizes and styles are kept in their scripts. No TeX installation is needed for the standalone NumPy appendix, which does not render figures.

## Labs in textbook order

Script IDs are stable identifiers and differ from printed chapter numbers. The handouts preserve the textbook's tasks; numbered references point to the corresponding chapter in the textbook.

| Chapter | Topic and handout | Script |
| --- | --- | --- |
| 1 | [Mathematical Language and Learning from Data](labs/01-ch01.md) | [`ch01_learning.py`](code/ch01_learning.py) |
| 2 | [Logic, Quantifiers, and Mathematical Proof](labs/02-ch15.md) | [`ch15_logic.py`](code/ch15_logic.py) |
| 3 | [Vectors, Geometry, and Similarity](labs/03-ch02.md) | [`ch02_geometry.py`](code/ch02_geometry.py) |
| 4 | [Matrices, Linear Systems, and Least Squares](labs/04-ch03.md) | [`ch03_systems.py`](code/ch03_systems.py) |
| 5 | [Eigenvalues, Singular Values, and Low-Rank Structure](labs/05-ch04.md) | [`ch04_spectral.py`](code/ch04_spectral.py) |
| 6 | [Calculus for Change and Approximation](labs/06-ch05.md) | [`ch05_calculus.py`](code/ch05_calculus.py) |
| 7 | [Multivariable Calculus and Matrix Derivatives](labs/07-ch06.md) | [`ch06_gradients.py`](code/ch06_gradients.py) |
| 8 | [Optimization for Learning](labs/08-ch07.md) | [`ch07_optimization.py`](code/ch07_optimization.py) |
| 9 | [Probability, Random Variables, and Distributions](labs/09-ch08.md) | [`ch08_probability.py`](code/ch08_probability.py) |
| 10 | [Statistical Inference and Generalization](labs/10-ch10.md) | [`ch10_inference.py`](code/ch10_inference.py) |
| 11 | [Linear Regression and Regularization](labs/11-ch11.md) | [`ch11_regression.py`](code/ch11_regression.py) |
| 12 | [Stochastic Processes and Time Series](labs/12-ch16.md) | [`ch16_time_series.py`](code/ch16_time_series.py) |
| 13 | [Classification, Likelihood, and Information](labs/13-ch12.md) | [`ch12_classification.py`](code/ch12_classification.py) |
| 14 | [PCA, Clustering, and Latent Structure](labs/14-ch13.md) | [`ch13_unsupervised.py`](code/ch13_unsupervised.py) |
| 15 | [Neural Networks and an Integrated Learning Project](labs/15-ch14.md) | [`ch14_neural_networks.py`](code/ch14_neural_networks.py) |

The [NumPy appendix](code/appendix_numpy.py) checks shapes, broadcasting, copies, solvers, transformations, stable losses and finite differences.

## Run and validate

```sh
python3 scripts/run_all.py
python3 scripts/verify_labs.py
```

`run_all.py` runs the 15 labs in textbook order then the logic-foundations, Bayesian-network, learning-theory, MDP, universal-approximation and geometric examples, and the appendix. Scripts write numerical JSON records to `build/results/` and figures to `book/figures/`; these folders are created automatically. Keep `code/lab_support.py` beside the scripts. The manuscript is not required; figure rendering requires the TeX setup above.

`verify_labs.py` runs the chapter scripts in a temporary copy and checks 27 additional regression cases. It writes its report, results and figures under `build/validation/`. A nonzero exit signals failure. The appendix contains its own assertions and is exercised by `run_all.py`.

Randomized examples use explicit seeds. Chapter records include software versions, generator information and source hashes. Numerical checks illustrate and test finite examples; they do not prove the general claims in the textbook. Exact output bytes can differ across platforms and library versions.

All datasets are deterministic toy examples or seeded synthetic samples. The scripts define their generation and train/validation/test splits; there are no external dataset files to obtain.

## Markov decision processes

Chapter 12 now includes finite discounted MDPs. Run `python3 code/mdp.py` to reproduce the battery example, evaluate all four deterministic policies, check the randomized policy, and solve for the optimal policy with value iteration. It saves `build/results/mdp.json`, including the Bellman residual and its certified value-error bound. This example needs NumPy and no TeX installation. See the [Chapter 12 lab](labs/12-ch16.md) for the task.

## Universal approximation

Chapter 15 includes sigmoid, nonpolynomial-activation and deep ReLU approximation theorems, plus vector-output and integral-error variants. Run `python3 code/universal_approximation.py` to construct ReLU interpolants without training, check exact errors for the square function, and compare integral and uniform errors for a step approximation. The script saves `build/results/universal_approximation.json` and `book/figures/ch14/approximation.pdf`/`.png` using the textbook's fonts. It requires the TeX setup above. See [Part D of the Chapter 15 lab](labs/15-ch14.md#part-d-construct-an-approximation-before-training).

## Grammar, semantics and fuzzy logic

Chapter 2 now distinguishes grammar, model semantics, logical completeness and arithmetic incompleteness, and introduces fuzzy logic. Run `python3 code/logic_foundations.py` to parse propositional formulas, check valuations and finite first-order structures, and reproduce the fuzzy-rule example and membership plot. It saves `build/results/logic_foundations.json`. The plot uses the book's Latin Modern fonts and requires the TeX setup above. See the [Chapter 2 lab extension](labs/02-ch15.md#grammar-models-and-graded-rules). These finite checks do not prove the completeness or incompleteness theorems.

## Bayesian inference and networks

Chapter 10 includes sequential Bayesian updating, discrete hypothesis posteriors, DAG factorization, conditional independence and d-separation, explaining away, exact variable elimination, and beta learning of a CPT row. Run `python3 code/bayesian_networks.py` to reproduce the examples, numerical checks, and matching-font network plot. See the [Chapter 10 extension](labs/10-ch10.md#bayesian-inference-and-networks). The script checks a finite specified model; it does not establish causal validity.

## PAC learning, VC dimension and dimensionality

Chapter 10 now covers realizable and agnostic PAC learnability, shattering and VC dimension, finite-class bounds, neighborhood sparsity, and squared-distance concentration. Run `python3 code/learning_theory.py` to reproduce the exact finite examples and the seeded simulations. See the [Chapter 10 learning-theory lab](labs/10-ch10.md#capacity-and-high-dimensional-geometry). Both figures use the textbook's Latin Modern fonts and require the TeX setup above.

## Additional geometry and numerical examples

Run `python3 code/audit_geometry.py` for the logic parse tree, least-squares response-space projection, and eigenvector diagrams. The script also checks the non-diagonal SVD, Cholesky factorization, three-state stationary distribution, Newton steps, and a classical Gram-Schmidt versus Householder QR comparison. It uses the textbook’s Latin Modern fonts and writes `build/results/audit_geometry.json`.
