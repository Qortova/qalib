# Theory

One page per method. Each page gives:

- the definition exactly as Herschel computes it;
- the conventions that change its numbers, with their decision IDs (see [decisions](../decisions.md));
- how it is tested;
- the literature it was written from.

Herschel's methods were implemented from these sources. Open implementations (scikit-learn, R
`pls`, R `mdatools`) were only run, to compare outputs; their code was not read (decision D-003).
These pages are the record of that.

Notation: $X$ is the $n \times p$ matrix of spectra, one per row; $x$ is one spectrum; $\bar x$
is its mean over its $p$ points; $A$ is the number of components; $c$ is a confidence level.

```{toctree}
:maxdepth: 1
:caption: Preprocessing

centring-scaling
snv
msc
savitzky-golay
detrending
region-selection
```

```{toctree}
:maxdepth: 1
:caption: Models

pca
pls
pcr
pls-da
```

```{toctree}
:maxdepth: 1
:caption: Diagnostics

hotelling-t2
q-residuals
cross-validated-limits
vip
```

```{toctree}
:maxdepth: 1
:caption: Validation

validation
```

Each page lists its own references. Before a release, every citation is checked against the
original publication.
