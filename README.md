# Pyrefly shape library prototypes

An open-ended workspace for experiments with semantic shape types and Pyrefly.
Each prototype lives in its own directory with its own goals, modeling notes,
and instructions. Kernel authoring is one exploration, not a constraint on
future experiments; a semantically typed linear algebra library, for example,
would be a separate prototype here.

## Prototypes

- [Runtime shapes, v0](runtime-shapes-v0/README.md) tests whether one native
  signature can drive static and runtime checks and generate pytest or
  Hypothesis inputs. It also runs a subset of the shape DSL on concrete shapes.
- [Shapes for kernels, v1](pyrefly-shapes-for-kernels-v1/README.md) explores
  checked contracts between host arrays and Triton and JAX Pallas kernels.
  The [boundary/corpus guide](pyrefly-shapes-for-kernels-v1/BOUNDARY_AND_CORPUS.md)
  describes the shape relationships the examples exercise; the
  [Gluon/CuTe notes](pyrefly-shapes-for-kernels-v1/OTHER_KERNEL_DSLS.md) record
  lessons for future prototypes.
