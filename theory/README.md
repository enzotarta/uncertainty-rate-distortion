# Gaussian-source theory

`urd_demo.py` is a Monte Carlo illustration of the three converse theorems on a Gaussian source under MSE. Nothing in this folder needs a GPU, a dataset or a checkpoint.

## Run

    pip install -r requirements.txt
    python urd_demo.py

## Figure

The closed-form linear-Gaussian bowl `D*(R, U) = (sigma - sqrt(U(2^{2R}-1)))^2 + U` (and `D = U` once `U(2^{2R}-1) > sigma^2`) at three rates (R = 0.5, 1, 2 bit/sample), with empirical points from four channel families overlaid at R = 1:

- linear-Gaussian (alpha matched to U): sits on the bowl; this is the equality case of Th. 1 (and Th. 3 on the right arm).
- tanh, cubic, V_M-matched: continuous non-linear mean, rescaled so V_M = U(2^{2R}-1) matches the linear case. The gap is the Cauchy-Schwarz slack predicted by Th. 3 for non-linear E[Xhat|X].
- K=2 Lloyd-Max: discrete output, so the rate is at most 1 bit. Th. 2 and Cor. 2 cover this case.

## Numerical checks

    python check_theory_claims.py

Prints: the coincidence of the linear-Gaussian bowl with the Gaussian R-D-P function (W2 perception) on `[U*, U_P=0]`; `U*`, `D*(R, U*)` and `U_P=0` at three rates; the 3-level entropy-coded quantiser (entropy <= 1 bit, distortion 0.349) that lies below the two-class envelope of Cor. 2; the gap of K-level Lloyd-Max quantisers to the Shannon bound; and the largest gap between the Laplacian and the Gaussian bowls at R = 0.25 and 2. These checks need only numpy and scipy. The functions are in `urd_theory.py`, which `analysis/verify_claims.py` and the notebooks also use.

`../notebooks/02_converses.ipynb` covers the same results, with further numerical checks of each statement.
