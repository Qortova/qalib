# API reference

## Pipeline

```{eval-rst}
.. currentmodule:: qalib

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
.. currentmodule:: qalib.preprocessing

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
.. currentmodule:: qalib.models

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
.. currentmodule:: qalib.diagnostics

.. autosummary::
   :toctree: generated
   :nosignatures:

   t2_limit
   q_limit
   cv_limit
```

## Validation

```{eval-rst}
.. currentmodule:: qalib.validation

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
.. currentmodule:: qalib.metrics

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
.. currentmodule:: qalib.runtime

.. autosummary::
   :toctree: generated
   :nosignatures:

   load
   loads
   Model
   Result
   ModelFileError
```
