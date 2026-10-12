# Triton examples

Kernel inventory: v1 includes every `@triton.jit` body in the top-level
numbered tutorials 01–12, including the separate numbered
`06-fused-attention-ws.py`, both kernels in 08 and 10, all five matmul
kernels plus `_compute_pid` in 09, and all four split-K kernels in 12.
Tutorial 06's warp-specialized version lives in
`test_attention_ws_numbered.py`; tutorial 09's four additional variants live
in `test_persistent_matmul_variants.py`. This inventories kernel bodies, not
full hardware execution or proof of every host wrapper. The multi-CTA
tutorial 15 is intentionally excluded: its distributed loops require a
`tl.range(multi_cta=True)` frontend feature absent from PyPI Triton 3.8.0.
There are no top-level numbered tutorials 13 or 14 in this checkout.
Unnumbered warp-specialized attention files and most of the separate CPU
tutorial tree are outside this inventory; Gluon is a separate DSL. The
additional `test_cpu_vector_add_tiled.py` preserves the CPU tutorial's
multiple-tiles-per-program loop, checks the launch shape and tile metadata,
and includes a negative fixture in which the original Y load rejects a
pointer tagged with another allocation length. Its CPU interpreter test
checks the partial last tile.

`test_block_scaled_matmul.py` retains tutorial 10's Blackwell descriptor and
CDNA4 packed-pointer kernels. Its host validators check packed shapes,
scale-array shapes, declared output dtype, and layout/device requirements;
virtual-target frontend compilation covers both kernels. The validators do
not construct descriptors or establish GPU numerical correctness.
`test_programmatic_dependent_launch.py` retains tutorial 11's vector-add
kernel and checks its shape contract; GPU-dependent launch ordering is not
statically proven. `test_split_k_matmul.py` retains tutorial 12's four JIT
bodies and checks input/output and scratch shapes at the host boundary.
Neither program-ID scheduling nor split-K iteration coverage is proven by
the current semantic types.

`test_persistent_matmul.py` keeps tutorial 09's persistent tiling loop and
its grouped-ID helper intact. Both input matrix extents/strides and output
`[M,N]` use the generic `InPointer`/`OutPointer` types. Clamped row and
column offsets carry the `M`/`N` bounds into masked K loads; the output
store checks both axis masks. A tiled output layout additionally caps the
program grid at `NUM_SMS`, matching the loop's program stride, and checks
shape, tile and persistent-scheduler metadata before launch. The frontend
compiles the complete kernel; CPU interpretation compares irregular M/N/K
sizes and padded/transposed input strides against Torch. The interface
enforces compatible FP16 shapes, positive
input strides and block sizes, but it does not prove that `_compute_pid`
visits every output tile exactly once or that each K iteration advances the
correct allocation. Distinct strides remain tied to the pointer views; the
output addresses use `Offsets` with both tile shape and address steps,
not a matrix-specific allocation type.

`test_persistent_matmul_variants.py` contains tutorial 09's nonpersistent,
host-descriptor TMA, persistent TMA, and device-descriptor persistent kernels.
The ordinary pointer kernel also has a checked Torch shape/stride boundary
and CPU interpreter coverage. All four bodies compile through Triton's
frontend, including both persistent-TMA epilogue branches. Descriptor
provenance and hardware execution are not validated; the stub overload for
making a tensor descriptor preserves row-major pointer shapes and strides,
but does not prove that a device descriptor is constructed and used safely.

`test_grouped_gemm.py` covers tutorial 08's indirect matrix pointers and
packed per-group size/leading-dimension arrays. `checked_problem` checks the
contracting dimension of each pair statically and at runtime; the grouped
adapter verifies every concrete matrix's dtype, device, positive whole-tile
dimensions, and row-major element strides before allocating outputs and
packing the five device arrays in the kernel's expected order. The original
unmasked kernel compiles to TTIR, and the CPU interpreter checks two groups
of differing shapes. The list of different problem dimensions is necessarily
heterogeneous: static checking establishes each pair's relationship but
cannot currently express the value-dependent contents of the packed size and
pointer arrays, nor prove the kernel's dynamic group/tile scheduling. The
kernel represents A and B as read-only pointer tables and C as a writable
pointer table. Loading one table entry produces an indirect pointer with
gradual per-problem dimensions and row stride; its tile shape remains checked
through generic pointer arrays and `tl.dot`. A and B are physically
indistinguishable tables, so their ordering is checked by the host adapter,
not by distinct kernel-side types. The launch casts validated Torch arrays
to these table types; those casts do not independently validate their contents.

### Why grouped GEMM's packed tables lose shape information

The pointer tables and packed integer tables are separate device allocations,
but their entries describe one heterogeneous problem at the same index `g`:
`A[g]: [M_g, K_g]`, `B[g]: [K_g, N_g]`, and `C[g]: [M_g, N_g]`.
`sizes[3*g:3*g+3]` supplies `(M_g, N_g, K_g)`, while the corresponding
leading dimensions specify each matrix's physical row stride. Their agreement
is a property of the *contents* and common index of all five tables, not of
the individual pointer-table shapes. Unlike packed low-precision values in
block-scaled matmul, "packed" here means flattened per-problem metadata.

Inside the unchanged kernel, the checker sees integers loaded from `sizes`
and `g_lds` and unshaped indirect pointers loaded from the three address
tables. Recovering precise shapes for `a`, `b`, `c`, and the `tl.dot` in each
iteration would require a way to bind freshly loaded `M_g`, `N_g`, `K_g`, and
strides as related symbolic integers for that particular `g`. It would also
need a dependent relation between the entries of every table, so that a
pointer loaded at `g` has the allocation shape and stride witnessed by those
integers. The current type system cannot express or infer those nested,
cross-referenced bindings from separately loaded device arrays. `tl.dot`
still checks the *block* contraction dimensions, but it cannot prove that
those blocks came from compatible `g`th matrices.

At the Python boundary, `checked_problem` checks each input pair separately
and `checked_grouped_gemm` verifies every concrete allocation and packs the
tables in matching order. It returns `list[Tensor]`, however, with no static
relationship between each output shape and its corresponding input pair. For
a statically known heterogeneous tuple of problems, expressing the complete
output tuple would require a mapping over its elements that retains each
element's distinct `(M_g, K_g, N_g)` binding and computes `[M_g, N_g]`;
fixed-arity overloads could cover a few cases but would not scale. A plain
homogeneous list cannot expose individually known shapes without additional
type-system support, even if such a tuple-mapping operator exists. Runtime
validation remains a sound boundary strategy for dynamically sized groups;
neither that validation nor a future tuple map would alone prove the packed
device tables agree with the indirect loads inside the kernel.

`test_grouped_gemm_tma.py` retains tutorial 08's second kernel, whose TMA
descriptors load A as `[M,K]` and B as `[N,K]`, then transpose the B tile
for `tl.dot`. Its checked float16 boundary requires whole tiles, nonoverlapping
row-major layouts, aligned row strides, matching devices, and CUDA compute
capability 9 or newer. Both FP16 and FP8 kernel branches compile to TTIR for a
virtual Hopper target; CPU tests validate rejected host inputs, but descriptor
loads do not execute in the CPU interpreter. The float16 adapter does not claim
to validate FP8 inputs or prove that packed per-group metadata matches the
indirect device pointers. GPU lowering and numerical execution are untested.

`test_extern_functions.py` checks tutorial 07's original `libdevice.asin`
kernel. A checked host view requires a contiguous float32/float64 vector,
binds its length to the masked input and output pointers, and checks the
launch grid and block size. Triton's frontend compiles the real external
call. The CPU interpreter does not implement `libdevice.asin`, so its test
substitutes an identity function *only during interpretation* to exercise
pointer arithmetic and partial-tile masking; numerical asin correctness on
GPU is not claimed. The type rule for `libdevice.asin` preserves the tile
shape; it does not capture the operation's numerical domain.

`test_attention_backward.py` adds tutorial 06's full backward kernel and its
two dK/dV and dQ JIT helpers. The checked host boundary relates contiguous
FP16 Q/K/V/dO and dQ/dK/dV `[B,H,T,D]` allocations to float32 saved M/Delta
`[B,H,T]` and a `(T/BLOCK_N1, 1, B*H)` launch. All gradients share a grid
only when `BLOCK_M2 == BLOCK_N1`; other whole-block and power-of-two
restrictions are checked before launch because neither scan masks its tails.
The adapter currently uses noncausal, same-length self-attention with scale
one; it does not infer the provenance of saved M/Delta. Generic allocation
pointers are lowered to existing head-local tile types after a checked
batch/head address calculation. The inner helpers check contraction axes and
pointer advances, but the program-ID arithmetic and iteration coverage are
still only an intended layout. Triton's frontend compiles the complete
kernel; the CPU interpreter agrees with an independent Torch gradient.
The upstream float `LN2: tl.constexpr` receives one stub-only diagnostic
because the v1 `tl.constexpr` stub models integer metadata.

`test_attention_backward_preprocess.py` retains tutorial 06's unmasked
attention-backward preprocessing body. Two contiguous `[B,H,T,D]` inputs
produce a float32 `[B,H,T]` delta by reducing features per query; the checked
grid is `(T/BLOCK_M, B*H)`. Generic allocation pointers preserve the host
axes and unit feature stride, while the existing head-selection and tile
address types express the arithmetic within each program. The checked adapter
requires matching shapes, dtypes, devices, contiguous layouts, whole query
blocks, and power-of-two `D` because the original loads and stores have no
tail masks. Frontend and CPU tests check the unchanged body, but the types
alone do not prove that the flattened `program_id(1)` addresses the intended
batch/head pair. The static pointer's first two strides are gradual (`int`);
contiguity is checked at the host boundary.

`test_layer_norm_backward.py` retains both Triton backward kernels: a fused
input-gradient/partial-gradient stage and a final reduction from
`[Groups, Cols]` scratch to two `[Cols]` weight/bias gradients. It names
selected input/output rows, scratch tiles, and the scalar
lock pointer separately instead of rebinding upstream parameters; comments mark
departures. It writes DX and grouped partial weight/bias gradients, so the
checked host call explicitly allocates `[Groups, Cols]` scratch buffers and
zero-initialized `[2 * Groups]` lock/count storage. The output layout checks
one program per row, shared row strides, the column count and block width,
and the group-size launch argument. `checked_grouped_scratch` and
`checked_group_locks` validate the extra allocations before presenting generic
`InOutPointer` scratch views and a role-specific lock pointer at launch. The
scratch row is a rank-one pointer; adding
column offsets creates an `InOutTilePointers` address array. A scalar lock
pointer and its paired count pointer retain distinct roles. Frontend compilation
and CPU interpretation
check both stages, including accumulation when multiple rows share a group,
the final masked column tile, and a partial final reduction row. The reduction
uses generic dense matrix pointers; two-dimensional pointer arrays and their
row/column mask bind its scratch shape to its output columns. Partial buffers
are *not* final weight/bias gradients. Host allocation and shape
contracts are checked, but static types do not prove atomics, lock release,
or that saved mean/rstd values belong to X. The lock array's `2 * Groups`
length is enforced by `checked_group_locks` at runtime; Pyrefly does not infer
it from the generic pointer arithmetic. Older example-specific row/scratch
classes still exist in unrelated portions of the copied v0 overlay.

`test_attention_ws_numbered.py` retains all seven JIT bodies in the separately
numbered warp-specialized variant of tutorial 06. The forward and backward
entrypoints compile through the Triton frontend, and the backward preprocess
has CPU interpreter coverage. This fixture does not check the tutorial's
autotuner or full host attention wrapper; descriptor execution and numerical
forward/backward attention still require a suitable GPU. Four localized
diagnostic suppressions record limits in the existing tensor operations.

`test_attention_forward.py` retains the executable bodies of Triton's tutorial
06 descriptor-based forward kernel and its two JIT helpers. The signature
annotations use legacy-style global `IntVar`s because Triton's JIT source
reader does not accept generic `def kernel[T]` syntax; `typed_triton.jit` removes
the semantic annotations and preserves the bodies. The checked host layout
accepts contiguous FP16 Q/K/V `[B,H,N,D]`, enforcing their matching axes,
head-dimension and block restrictions, and grid `(N/block_m, B*H)`.
`checked_attention_input` and `checked_attention_stats` present validated
Torch allocations as the flattened descriptor and `[B*H,N]` statistics
pointers. The adapter allocates matching output and statistics buffers, then
launches the typed kernel with grid metadata validated by the layout.

The original noncausal, non-FP8 forward body compiles to TTIR for CUDA 90
without a GPU, and CPU tests exercise allocation and grid rejection. This
does **not** prove GPU lowering or execution: no end-to-end GPU numerical
test was run, and Triton's descriptor kernel cannot be executed
in our CPU interpreter. The adapter deliberately requires equal Q and K
sequence lengths and whole blocks, since the kernel makes unmasked descriptor
loads and stores. The generic `tl.InOutPointer` and `tl.OutPointer` types
remain stub-only annotations; the conversion functions return the original Torch tensors
after checking shape and contiguity. Direct unvalidated GPU launches bypass
these host checks. Three expected body diagnostics remain suppressed in the
FP8/warp-specialized paths (reshape/join and transposed dot); the v1 stubs
cannot prove those paths. Program-ID arithmetic and descriptor offsets still
need a proof of full grid coverage, not just a checked host grid size.

`test_layer_norm.py` preserves the forward kernel algorithm from Triton's
`python/tutorials/05-layer-norm.py`. Its selected input and output row pointers
use fresh local names instead of the upstream `+=` parameter rebindings, as
documented beside those lines. The
checked Torch boundary ties input and output to the same `[Rows, Cols]` and
element strides `[Stride, 1]`, weight and bias to `[Cols]`, and mean and
inverse standard deviation to `[Rows]`. Its output allocation deliberately
preserves padded input rows: the kernel takes **one shared** `stride`
for input and output. `row_output` launches exactly one program per row and
checks that `N`, `stride`, and `BLOCK_SIZE` match the host allocation and
metadata. The block width may be smaller than the column count because the
body loops over successive column blocks. CPU interpretation checks a 5×7
input with row stride 11 and block width 4 against Torch layer norm; the
same algorithm also compiles to TTIR.

The `x_row = X + row * stride` and `y_row = Y + row * stride` expressions
produce ordinary 1D allocation pointers; there are no selected-row subtypes.
Only those lower-rank pointers accept 1D column offsets. A type-only negative
fixture rejects unshifted matrix pointers plus columns, while the adapted
layer-norm body type-checks. This checks row selection and declared row stride,
but does **not** prove
that the row index lies inside `Rows`, that all rows are visited, or that the
mask protects every address. It does not prove row-index bounds or prevent
reusing the original matrix pointer to select a second row.
The checked host shape/stride boundary and
launch metadata remain stronger guarantees than this local analysis. The
scalar statistics add a second boundary pattern beyond previous
single-output examples.

`test_low_memory_dropout.py` preserves both executable kernels from Triton's
`python/tutorials/04-low-memory-dropout.py`. Generic unit-stride `[N]` pointer
annotations bind input, keep-mask, and output lengths to `n_elements`. The
explicit-mask boundary checks a boolean keep-mask against the floating-point
input's length and device; the seeded boundary checks an integer seed. Both
check `0 <= p < 1`, retain the input dtype on output, and use `tiled_output`
to bind launch count, length, and block width. Zero-length arrays return
without launching. The `tl.rand` stub gives program-shifted offsets a random
tile of the same width, which the unchanged `tl.where` carries to the store.
Frontend and CPU-interpreter tests cover both forms and partial final tiles.
Neither per-lane mask implication nor RNG equality with Pallas is claimed.
Here `x_keep` is an input *dropout decision*, distinct from Triton's
`mask=offsets < n_elements` bounds guard. The annotations check allocation
lengths and tile widths, but do not prove that every mask protects the exact
pointer expressions used by a load or store. `tl.rand(seed, offsets)` uses
global element offsets; changing tile width need not change the offset
associated with an element.

`test_vector_add.py` keeps the kernel body from Triton's
`python/tutorials/01-vector-add.py` alongside the tutorial's handwritten
`add(x, y)` host wrapper and an explicit checked boundary. The original kernel
statements are unchanged. The handwritten wrapper preserves the tutorial's
`empty_like` allocation, device assertion, `n_elements`, metadata-dependent
grid, and `BLOCK_SIZE=1024` launch. Its one CPU-testing adaptation is to read
the device from the inputs inside the function instead of binding the tutorial's
module-level `DEVICE` to an available GPU at import time. The tests cover JIT
annotation translation, real frontend compilation, interpreter execution,
and agreement between upstream and checked launches at block size 1024.
Only reusable offline TTIR setup lives in
`testing.py`. Run the same unittest module in normal and interpreter modes
from the v1 root; see `../README.md` for commands and the upstream wrapper
audit. Tests requiring the other mode are explicitly skipped in each run.
The checked call is `checked_add(as_host_tensor(x), as_host_tensor(y))`.
`checked_vector` validates unit-stride host inputs and output, preserves
their common symbolic length in its pointer types, and derives `n_elements`.
The evaluated kernel annotations also enable a pre-run check for direct
launches. The checked host function verifies shared lengths and devices,
metadata, and output allocation; kernel bodies remain unchanged. Its
`tiled_output` layout derives the program count from the checked 1D output
length and block size, then checks `n_elements` and `BLOCK_SIZE` at launch.
Empty inputs return without launching a zero-sized grid; the upstream wrapper
remains unchanged for comparison.

The 1D address and bounds-mask types carry a separate launch-grid-axis tag
in addition to their existing origin category. A type-only fixture accepts
a load/store whose pointers and masks both use `program_id(0)`, but rejects
the same-shaped mask built from `program_id(1)` for either operation. This
checks an axis mismatch, not numerical equality of pointer and mask offsets
or the host grid-to-tile mapping. A branch joining axis-zero and axis-one
offsets does not widen the mismatch away: using those offsets on only one
side of a load or store is rejected. An untagged axis (`-1`), produced by
unknown scalar arithmetic or a nonliteral `program_id` axis, can match
another untagged axis without establishing a grid relationship. The example
suite runs Pyrefly with `--error unused-ignore`, so these negative fixtures
fail if their expected diagnostics disappear.

`test_fused_softmax.py` keeps the body of Triton's
`python/tutorials/02-fused-softmax.py` and its handwritten launch. Its
`InPointer[[Rows, Cols], [InputStride, 1]]` and
`OutPointer[[Rows, Cols], [OutputStride, 1]]` annotations relate the 2D
allocations to the element row-stride arguments, row index, 1D column tile,
mask, and reduction. The vector-add pointers use `[[N], [1]]`: their raw
offsets do not multiply an input stride. Selecting a row returns an ordinary
lower-rank `InPointer` or `OutPointer`; adding a tile of offsets produces
`InTilePointers` or `OutTilePointers`, whose stride must match the selected
pointer. These rules replace the specialized row-pointer and row-tile-pointer
classes. Both `BLOCK_SIZE` and `num_stages` remain Triton constexprs. The
upstream wrapper chooses launch occupancy using GPU properties and warmup;
the interpreter branch uses four programs because those properties and warmup
are not available on a CPU-only machine. The interpreter test exercises
non-power-of-two columns, padded input rows, and a grid-stride row loop. The
frontend-only test compiles the same body to TTIR. GPU occupancy and final
lowering have not been tested on a device.

The softmax wrapper remains handwritten: its row strides, dimensions, and
occupancy rule are explicit host-side choices. A `grid_stride_output` layout
binds actual output rows and columns and checks `BLOCK_SIZE` at launch. Its
grid may have fewer programs than rows: the unchanged kernel iterates over
rows using `tl.num_programs(0)`. The layout checks launch arguments and grid
range, and checks that its power-of-two block covers every output column.
It does not prove that the row loop matches the grid scheduling.
Its host signature accepts a checked `host_tensor.Tensor[[Rows, Cols],
[InputStride, 1]]` and returns `torch.Tensor[[Rows, Cols]]`. A Torch caller uses
`softmax(as_host_tensor(x))`; the converter checks the 2D shape and unit inner
element stride, and returns the *same* Torch object as a host-layout view.
Its one-argument overload records the row stride as unknown `int`. An optional
explicit target type can also check literal dimensions or element strides.
`checked_matrix` turns the host view into a static `tlt.InPointer` or
`tlt.OutPointer` view, deriving the row stride and dimensions; it also checks
output row non-overlap. The explicit launch no longer casts the kernel to
`Any`; its static signature checks pointer direction and argument count. The
kernel uses real, evaluable `tlt` annotation markers, so this example does
not require postponed annotations.

This is a partially static boundary, not full dependent typing: a generic
`int` row stride returned by the one-argument converter is not a fresh
symbolic stride bound to the allocation. Pyrefly also widens the kernel's
module-level `IntVar` dimensions and strides to `int` at the launch site. A
negative static probe rejected reversed input/output pointers and an
incorrectly shaped host tensor passed to `as_host_tensor`, but
**accepted** swapping the two row-stride arguments at the kernel call.
`@typed_triton.jit` registers a pre-run check of the evaluated pointer and scalar
annotations: actual array dimensions and element strides bind symbolic values,
and launch scalars must agree with them. The interpreter tests verify that
swapped strides and a mismatched input width fail before running the kernel.
Full *static* binding of the kernel's symbolic call signature remains future
work; no GPU execution or runtime overhead measurement has been performed.

`test_strided_copy.py` probes the general rule without changing either tutorial
body. Its evaluated `tlt.InPointer`/`tlt.OutPointer` annotations use the same
shape-and-stride allocation model as the checked host examples; direct launches
also validate their array dimensions, element strides, and scalar arguments
before running. These tests do not yet provide a separate checked Torch host
wrapper or a checked launch layout. Its 1D kernel reads a sliced array at
`offsets * input_stride`, while its
2D kernel selects a row using its row stride and reads columns using their
independent column stride. CPU tests use contiguous, sliced, and transposed
inputs; both kernels also compile to TTIR without a GPU. `tl.arange` supplies
logical indices and has no stride parameter: the kernels explicitly multiply
by the element stride to construct physical addresses. The stubs type raw
offsets as stride 1 and scaled offsets as their multiplier's stride. Masks
compare logical indices to logical lengths *before* scaling. A Pyrefly negative
probe rejected unscaled offsets into a strided pointer, multiplication by a
different stride, and comparison of physical addresses with a logical length.
These semantic checks do not prove that an arbitrary grid covers the whole
allocation or that all addresses are in bounds; the kernel author supplies the
shape/stride contract, and a safe Python boundary must validate that contract.

For the one-dimensional probes, `Mask` and tiled pointer arrays also carry an
offset-origin tag. `tl.arange(0, BLOCK_SIZE)` is local to the tile, while
adding `program_id * BLOCK_SIZE` marks a program-shifted tile. The tag survives
stride multiplication, so both `tl.load` and `tl.store` reject a mask derived
from unshifted offsets paired with program-shifted addresses. This is a
targeted consistency check, not full mask algebra: distinct expressions with
the same origin and grid-axis tags can still produce incompatible addresses
and masks, and `tensor` does not retain the mask after loading. Known,
different `program_id` axes are rejected by the 1D rules described above;
the 2D address rules and unknown-axis fallbacks do not prove such alignment.
Full validity propagation would need expression-sensitive index provenance
and rules for how tensor operations and store masks combine.

`test_matrix_multiplication.py` preserves Triton's tutorial 03 grouped
matmul body with annotations for full allocation shape, both element strides
per matrix, logical dimensions, block sizes, and grouping. Pyrefly checks the
tile-preserving kernel-to-kernel signature of the unchanged `leaky_relu`
helper. This helper retains `@triton.jit`: quoted
`tl.tensor[[BM, BlockN]]` annotations avoid Python evaluating a Triton type
that cannot be subscripted at runtime, while Pyrefly retains the exact tile
dimensions across the call. The activated matmul branch compiles to TTIR and
runs under the CPU interpreter; a negative type probe rejects a vector input.
The top-level kernel still uses `@typed_triton.jit` for pointer annotations and
launch checking. The prototype's `typed_triton.jit` returns a
`SemanticKernel[F]` object whose `__call__` re-infers the callable signature;
for polymorphic helpers it currently widens the return to
`tl.tensor[[int, int]]`. Direct `@triton.jit` preserves the helper's generic
callable type, including its exact tile dimensions. Triton's frontend accepts
this helper's **quoted** annotations because the AST visitor sees a string
literal, but visits and rejects the top-level kernel's unquoted symbolic
annotations such as `tlt.InPointer[[M, K], ...]`. This is a difference in
annotation syntax and wrapper typing, not an inherent restriction on JIT
helpers. Keep raw `@triton.jit` for annotated helpers in v1. The widening in
`SemanticKernel.__call__` is not a fundamental blocker: a dedicated helper
decorator could preserve the callable type if needed. Independently, a checked
launch interface could replace Triton's grid-indexed call with something
easier to type. Neither alternative is implemented or validated here. The
checked host call accepts padded left-hand rows and a transposed right-hand
input, constructs a 2D float16 output, and derives runtime strides; the
evaluated pointer annotations enable a launch hook that checks matching
symbolic scalar dimensions and strides. CPU interpreter tests compare with
Torch matmul; the normal-mode frontend compiles to TTIR.
The allocation pointers use the same generic `InPointer[Shape, Strides]` and
`OutPointer[Shape, Strides]` as the simpler kernels. Their 2D address operators
now return generic `InTilePointers` / `OutTilePointers` with allocation shape,
strides, tile shape, and a tag for which axis wraps. This preserves the
K-mask/load relation and output store shape; a negative type probe rejects
using a row mask where the left input needs a K-column mask. The expressions
that *construct* these address tiles and their masks still use v0-derived
row/column-specific types. Those are remaining prototype debt, not a reason
to keep a matrix-specific pointer type.
The boundary also checks the declared column stride of a transposed input;
the generic host-view overload must not infer unit stride when the caller
explicitly requests unconstrained column stride. A `tiled_output` layout
derives the one-dimensional grid from the checked output allocation and
`(block_m, block_n)`. It preserves the symbolic output shape and tile sizes;
its `launch` checks the actual `M`, `N`, `BLOCK_SIZE_M`, `BLOCK_SIZE_N`, and
`GROUP_SIZE_M` arguments against the layout before invoking Triton. This
ensures the requested program count matches the output tiles but does not
prove the grouped PID arithmetic inside the unchanged kernel. The K-loop
mask's bound `K - k * BLOCK_SIZE_K` widens to `int`, so mask-provenance and
grouped program-ID coverage remain outside the static proof. No GPU
compilation or execution has been tested.
