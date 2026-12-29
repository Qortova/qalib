# PLS discriminant analysis (PLS-DA)

`herschel.models.PLSDA(n_components=2, algorithm="nipals", center=True)` · model type `plsda`

## What it does

PLS-DA classifies spectra. It codes the classes as 0/1 indicator columns, fits PLS2 to them, and
assigns each spectrum to the class whose indicator is predicted highest.

## Definition

For $K$ classes, $Y_{ik} = 1$ if sample $i$ belongs to class $k$, otherwise 0. A [PLS](pls.md)
model of $A$ components gives $\hat y \in \mathbb{R}^K$, and:

$$
\hat k = \operatorname*{arg\,max}_k \hat y_k
$$

On ties, the first class wins. For two classes, the indicators' predictions sum to 1, so this
equals a threshold of 0.5 on the second class; `decision_function` returns
$\hat y_2 - \hat y_1$. T² and Q of the underlying PLS model flag spectra unlike any training
class.

## Conventions

- **Coding and rule (C-13):** one-hot 0/1 coding, largest prediction wins. Other rules, such as
  Bayesian thresholds or "no class", are not in v1.
- Class labels are stored in the model file as strings.

## Checked by

`test_models.py`: separates two and three well-separated classes, string labels included.
scikit-learn's classifier checks. In the parity reports, PLS-DA on tobacco's six origins has the
same class indicators as R `pls` fitted to the one-hot matrix, and the same predicted classes.

## References

- Ståhle L, Wold S (1987) Partial least squares analysis with cross-validation for the two-class
  problem: a Monte Carlo study. *Journal of Chemometrics* 1:185–196.
  <https://doi.org/10.1002/cem.1180010306>
- Barker M, Rayens W (2003) Partial least squares for discrimination. *Journal of Chemometrics*
  17:166–173.
  <https://doi.org/10.1002/cem.785>
- Brereton RG, Lloyd GR (2014) Partial least squares discriminant analysis: taking the magic
  away. *Journal of Chemometrics* 28:213–225.
  <https://doi.org/10.1002/cem.2609>
