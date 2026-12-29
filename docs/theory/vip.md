# Variable importance in projection (VIP)

`PLS.vip()`, `PLSDA.vip()`

## What it measures

VIP summarises how much each variable contributes to a PLS model's explanation of the responses,
over all components. The average of VIP² is 1, so values above 1 are often read as important.

## Definition

With normalised weights $\tilde w_a = w_a / \|w_a\|$ and the response sum of squares explained by
component $a$, $\mathrm{SSY}_a = (t_a^{\top} t_a) \sum_m q_{ma}^2$ (summed over the responses):

$$
\mathrm{VIP}_j = \sqrt{\, p\, \frac{\sum_{a=1}^{A} \mathrm{SSY}_a\, \tilde w_{ja}^2}{\sum_{a=1}^{A} \mathrm{SSY}_a} }
$$

By construction, $\sum_j \mathrm{VIP}_j^2 = p$. If the model explains none of the responses' variance, VIP is
undefined and `vip()` raises an error.

## Conventions

- **Which weights (C-16):** the fitted model's own. NIPALS models use the NIPALS weights $W$,
  as Wold defined VIP; SIMPLS models use the SIMPLS rotations $R$. The two give different VIPs
  for the same data.
- **Several responses (C-16):** $\mathrm{SSY}_a$ is summed over the responses, giving one VIP per
  variable. A per-response VIP is not in v1.

## Checked by

`test_models.py`: $\sum_j \mathrm{VIP}_j^2 = p$ for NIPALS and SIMPLS. In the parity reports, the
VIP of a SIMPLS model agrees with R `mdatools` (which fits PLS with SIMPLS) within $10^{-6}$ on four
datasets ($3 \times 10^{-12}$ to $10^{-7}$). The VIP
of a NIPALS model differs from it by 15–63 % on the same data, which is why the weights are named
in the convention.

## References

- Wold S, Johansson E, Cocchi M (1993) PLS: partial least squares projections to latent
  structures. In: Kubinyi H (ed) *3D QSAR in Drug Design*. ESCOM, pp 523–550.
- Chong IG, Jun CH (2005) Performance of some variable selection methods when multicollinearity
  is present. *Chemometrics and Intelligent Laboratory Systems* 78:103–112.
  <https://doi.org/10.1016/j.chemolab.2004.12.011>
- Mehmood T, Liland KH, Snipen L, Sæbø S (2012) A review of variable selection methods in
  partial least squares regression. *Chemometrics and Intelligent Laboratory Systems*
  118:62–69.
  <https://doi.org/10.1016/j.chemolab.2012.07.010>
