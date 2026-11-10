# API reference

## Pipeline

```{eval-rst}
.. currentmodule:: herschel

.. autosummary::
   :toctree: generated
   :nosignatures:

   SpectralPipeline
   Diagnostics
   Axis
   save_model
   dumps_model
```

## Preprocessing

```{eval-rst}
.. currentmodule:: herschel.preprocessing

.. autosummary::
   :toctree: generated
   :nosignatures:

   MeanCenter
   Autoscale
   SNV
   MSC
   SavitzkyGolay
   Detrend
   RegionSelect
```

## Models

```{eval-rst}
.. currentmodule:: herschel.models

.. autosummary::
   :toctree: generated
   :nosignatures:

   PCA
   PLS
   PCR
   PLSDA
```

## Diagnostics and limits

```{eval-rst}
.. currentmodule:: herschel.diagnostics

.. autosummary::
   :toctree: generated
   :nosignatures:

   t2_limit
   q_limit
   cv_limit
```

## Validation

```{eval-rst}
.. currentmodule:: herschel.validation

.. autosummary::
   :toctree: generated
   :nosignatures:

   ContiguousBlocks
   Interleaved
   RandomSubsets
   LeaveOneOut
   cross_validate_components
   select_n_components
   CVResult
```

## Figures of merit

```{eval-rst}
.. currentmodule:: herschel.metrics

.. autosummary::
   :toctree: generated
   :nosignatures:

   rmse
   sec
   sep
   bias
   r2
```

## Runtime

The reference runtime needs NumPy only.

```{eval-rst}
.. currentmodule:: herschel.runtime

.. autosummary::
   :toctree: generated
   :nosignatures:

   load
   loads
   Model
   Result
   ModelFileError
```
