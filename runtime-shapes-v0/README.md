# Runtime shapes, v0

One native Pyrefly signature can serve three purposes: static checking, runtime
validation, and generation of **jointly shaped** test inputs. Native shape
annotations can also protect a Python constructor or a Pydantic JSON boundary.
The first example is a NumPy weighted mean: `samples` has shape `[Samples, Features]`, `weights`
has shape `[Samples]`, and the result has shape `[Features]`. The signature is
the only place those relationships are specified.

## Try it

From this directory, with Python 3.12+:

```sh
uv venv --python 3.12
uv pip install -e '.[test]'
.venv/bin/python -m pytest -q
.venv/bin/pyrefly check --preset default --python-interpreter-path .venv/bin/python \
    runtime_shapes examples/{weighted_mean,dsl_flatten,pydantic_dataset,static_smoke,api}.py
```

- **pytest first:** `example_kwargs(weighted_mean, sizes={"Samples": 12,
  "Features": 3}, seed=42)` gives a reproducible pair of arrays. The demo
  parametrizes a few cases, including zero features, and compares against a
  separate implementation. No special pytest plugin or fixture registration.
- **Hypothesis:** `@given(kwargs_strategy(weighted_mean, elements={...}))` draws
  each shared dimension once, then delegates array contents and shrinking to
  `hypothesis.extra.numpy.arrays`. The demo supplies a positive weight strategy
  and checks that shifting all inputs shifts the mean by the same amount.
- **Runtime:** `@check_shapes` validates the inputs before calling the function
  and the return value afterward. A mismatch says which argument and which
  dimension failed. It supports literal axes, shared named axes, `Any` axes,
  one named variadic pack per array, fixed NumPy dtypes, and arithmetic over
  bound dimensions. It doesn't infer values by solving equations backwards.

See [the signature](examples/weighted_mean.py) and [the pytest and Hypothesis examples](examples/test_weighted_mean.py).
For findings and next steps, see [the report](REPORT.md).
Shape validity and numerical validity are separate: a correctly shaped weight
vector can still sum to zero. Defaults generate small arrays; use explicit
sizes or element strategies to cover domain-specific cases. Generators supply
only shaped keyword arguments, not other arguments or expected outputs.

## Pydantic and classes

The [Pydantic example](examples/pydantic_dataset.py) declares each field once:

```python
class WeightedDataset[Samples: IntVar, Features: IntVar](ShapeModel):
    samples: np.ndarray[[Samples, Features], np.dtype[np.float64]]
    weights: np.ndarray[[Samples], np.dtype[np.float64]]
```

`model_validate_json()` converts lists to NumPy arrays and validates the shared
sample count, reporting a mismatch on `weights`. Pyrefly sees the same fields:
for `WeightedDataset[4, 3]`, `summarize()` returns `[3]`. Unlike a separate
numpydantic shape declaration, there's no extra shape spelling for Pydantic.
This uses standard Pydantic v2 hooks, not a global plugin. The [FastAPI demo](examples/api.py)
uses the same class for JSON requests and the [endpoint test](examples/test_api.py)
uses it to generate example inputs. OpenAPI shows that the fields are arrays;
it does not express their shared extents. JSON list encoding can lose trailing
axes after a zero-length axis. Models check at validation, not on mutation.

For a [PyTorch module](tests/test_torch_module.py), put `@check_init` on the
constructor and `@check_method` on `forward`. `Int[In]` and `Int[Out]` bind
per-instance widths; `Batch` is fresh on every call. The tags are ordinary
Python metadata, not tensors, parameters, or buffers. For a
[dataclass](tests/test_instances.py), call `bind_shape_fields(self)` from
`__post_init__` instead. A class using tags needs space for a private instance
attribute; a slots-only dataclass is not supported by default.

## Running the DSL

The opt-in `dsl-overlay/shape_extensions` runs ordinary Python bodies of
`@shape_transform` / `@type_shape_dsl_function` rules on concrete dimensions.
It supports shape tuple construction, `sum`/`prod`, `concat`, axis reductions,
and fixed-core generalized ufunc broadcasting. `Invalid` rejects operands;
`gradual()` reports that a concrete prediction is unavailable. The tests run
published NumPy `_shapes.pyi` rules unchanged and compare with eager NumPy.

The `flatten` example calls a DSL rule in its return annotation. Pyrefly
infers `[12]` at a call with `[4, 3]`; at runtime the same rule validates the
actual result. The body has a targeted static suppression because the NumPy
`ravel` stub doesn't preserve the element count.

pytest selects the overlay for you. To use it in another Python process, put
`dsl-overlay` first on `PYTHONPATH`. Do **not** use that path for Pyrefly: the
static check uses the published shape packages. The overlay is not installed
by this project and is not a general replacement for `shape_extensions`.
Ordinary, non-DSL contracts work with the published package.

This is a NumPy-first prototype, not full jaxtyping parity. It reads deferred
native annotations on synchronous functions; nested shaped types, shape
comments, and general Python annotation expressions are out of scope. The
concrete DSL runtime does not implement the static checker's symbolic or
gradual evaluation, einsum, or einops primitives. Run only trusted DSL code.
