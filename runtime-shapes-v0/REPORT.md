# What makes runtime shape types useful?

**The strongest hook is a shape-aware data boundary:** declare a relationship
once and get input conversion, runtime validation, and test requests. Pyrefly
can then check how the same data is used downstream. A runtime checker alone
mostly saves assertions; a boundary plus generated tests saves work even for
someone who never turns on static checking.

## What the prototype showed

| Direction | Result | Boundary |
| --- | --- | --- |
| Runnable DSL | A small, opt-in `shape_extensions` overlay runs existing rules as ordinary Python over concrete dimensions. Published NumPy rules for reductions, repeat, reshape and batched matmul agree with eager results in the tested cases. Published Torch reshape, reduction and squeeze rules also agreed in CPU spot checks. | No Python reimplementation of the symbolic solver. `Invalid` rejects operands; a call to `gradual()` stops with “indeterminate,” not a made-up size. Pattern-language builtins such as einsum and einops are not implemented. |
| Runtime function checks | The same native annotation checks rank, fixed and shared axes, a named pack, NumPy dtype, arithmetic, and DSL-computed returns. Pyrefly still rejects mismatched weights after decoration and infers a flattened return size on concrete inputs. | Deferred annotations and direct shapes only; no inverse solver, nested/union contracts or JIT checks. Torch support here is eager shape checking, not dtype or device checking. |
| pytest and Hypothesis | `example_kwargs` recreates deterministic test arrays from a signature or model; tests can override named sizes to target edge cases. `kwargs_strategy` samples dimensions once and delegates values and shrinking to `hypothesis.extra.numpy.arrays`. | Shapes don't imply valid statistical data. Positive weights, finite values, good conditioning, and reference calculations are still test-author choices. The generated examples are small by default, not a numerical coverage guarantee. |
| Torch modules and dataclasses | A constructor binds class widths once. Two instances can hold different widths; batch axes are fresh per forward call. A dataclass can bind dimensions from multiple fields in `__post_init__` and reuse them in methods. | Tags are Python instance metadata, not registered Torch state. The example is eager CPU; it does not establish safety under tracing, `torch.compile`, shape-changing mutation, or device changes. |
| Pydantic and FastAPI | Native ndarray fields form a Pydantic request model. Valid JSON reaches a weighted mean; a length mismatch returns HTTP 422 at `body.weights`. The same model generates a valid request for the test. OpenAPI documents array fields; no endpoint-specific shape validation, conversion, or fixture arrays. | Pydantic v2 evaluates class annotations, so the demo uses direct dimensions, not arbitrary shape expressions. The JSON Schema projection is coarse; it does not express shared extents. JSON lists lose trailing axes after a zero leading extent. |

### Where existing tools fit

- [numpydantic](https://numpydantic.readthedocs.io/) already solves much of array
  validation, serialization, and schema generation. In a local 2.0.1 probe,
  a rank-two `Shape[int, int]` samples field and a rank-one `Shape[int]`
  weights field each validated and emitted useful field schemas, but accepted
  disagreeing sample counts. The prototype's purpose is not a better array
  codec; it's **one native dimension parameter with meaning across fields and
  downstream static code**. Reusing a mature codec is worth investigating.
- [jaxtyping](https://docs.kidger.site/jaxtyping/api/runtime-type-checking/)
  already makes per-call runtime shape checks convenient and supports dataclass
  construction. The extension worth pursuing is persistent class-level
  bindings for otherwise independent methods, coupled to a static type.
- [Hypothesis](https://hypothesis.readthedocs.io/en/latest/reference/strategies.html#numpy)
  already generates arrays and related shapes. The new part is deriving the
  joint draw from existing function or model annotations, not replacing its
  array strategies or shrinking.

### What I'd try next

1. **Lead with the request model, not the decorator.** Use a small real stats
   task: observations, labels, and optional sample weights flow from an
   externally supplied dataset into two analysis functions. Compare code needed
   for validation and tests with and without the contract. Treat HTTP as one
   adapter; the same model should help notebooks and batch jobs.
2. **Generate contract tests, not just input arrays.** From a shared axis,
   generate one valid payload and one with a single deliberately inconsistent
   occurrence; check that the boundary reports the right field. Export a valid
   request as a documentation example. Keep numerical invariants and
   resource limits separate, explicit, and user-controlled.
3. **Try shape-aware batching next.** A sample and a batch schema could derive
   stack/collate structure and detect misaligned fields. Padding, bucketing and
   ragged axes are choices, not facts implied by shapes. Compiler/export
   guards are a later consumer of the same bindings, not a reason to build a
   second symbolic engine.

For a durable library, replace the prototype's small annotation reader with a
shared, documented representation if Pyrefly exposes one. Put the matcher
and binding scope at the center; keep Pydantic, PyTorch lifecycle, test data,
and schema generation as adapters. The key test is whether a user with
**static checking switched off** still wants to write the annotation.
