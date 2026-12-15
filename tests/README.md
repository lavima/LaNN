# LaNN test suite

Unit tests for the `lann` package. They exercise the public API, check it
against independent reference computations, and record every bug found
during the code review. The tests only *read* the library. All test code is in
this directory.

## Running

From the repository root, using the project virtualenv:

```bash
.venv/LaNN/bin/pip install pytest          # once
.venv/LaNN/bin/python -m pytest tests      # full suite (~45 s on CPU)
.venv/LaNN/bin/python -m pytest tests -m "not slow"     # skip real Atari environments
.venv/LaNN/bin/python -m pytest tests --runxfail        # show the known bugs as real failures
.venv/LaNN/bin/python -m pytest tests/test_metrics.py -k macro -v   # a subset
```

Expected result today: **279 passed** (no open known bugs). The bugs BUG-01 to BUG-22 are
fixed, and their tests are now ordinary regression tests.

Requirements: the package's runtime dependencies (jax, numpy, optax, gymnasium,
ale-py, kagglehub) plus pytest. The tests force `JAX_PLATFORMS=cpu` so that
results are reproducible and no GPU is needed. No network access is
required, because the MNIST download is monkeypatched.

## Layout

| File | What it covers |
|------|----------------|
| `pytest.ini` | Suite configuration: `pythonpath`, strict markers, strict xfail, the `slow` marker |
| `conftest.py` | Forces CPU and provides the fixtures `key` and `linear_regression_data` |
| `helpers.py` | `known_bug` marker, `mse` loss, `time_limit` (infinite-loop guard) |
| `test_activation.py` | sigmoid, softmax (stability, shift invariance), tanh, relu, linear; jit/grad |
| `test_functions.py` | `max_pool` (known values, padding, strides, channels), `flatten` |
| `test_initializers.py` | `zeros`, Glorot/He normal, truncated and uniform; variance checked statistically for dense, conv (HWIO), sequence axes and batch axes; dtype, determinism, errors |
| `test_pytree.py` | `static_field` (defaults, default factories, missing values), static/dynamic partitioning, inheritance, treedefs, key paths, tree_map/jit/grad round trips, freezing and `replace` |
| `test_utils.py` | `dot_dict` attribute access and pytree registration |
| `test_modules.py` | `Linear`, `LinearActivation`, `Conv`, `RNNCell` (abstract interface), `LSTMCell` (`initial_carry`, the `(carry, x) -> (carry, h)` step against the LSTM equations) as a single layer and stacked in 1-3 layers inside one cell (against an unrolled reference, with jit, gradients to every layer and training), `RNN` with any `RNNCell` (full `(B, T, H)` sequence against an explicit loop and the LSTM reference, jit, gradients, trained `Sequential`) and stacked with `Sequential`, `LastStep`, `MaxPool`, `Flatten`, `Relu`, `Sequential` (including an end-to-end optax step), `iter_modules` |
| `test_metrics.py` | `Accuracy`, `PrecisionRecallFMeasure` (binary, micro, macro), `Metrics`; accumulate, reset, jit, merge, reduce |
| `test_evaluator.py` | `SupervisedEvaluator` with no metric, one metric and a collection |
| `test_trainer.py` | `TrainState`, callback hook order and early stopping, `SupervisedTrainer` (convergence, batching, step counter, metrics, determinism, immutability), `PrintEpochCallback`, `DQNTrainer` (validation and loop, using a fake Atari environment) |
| `test_validator.py` | `HoldoutValidator` split sizes, disjointness, shuffling, explicit indices, a missing split derived from the other two, error handling, end-to-end run |
| `test_reinforcement_learning.py` | `ReplayBuffer` stacking, episode boundaries, sampling invariants, wraparound, capacity validation; `make_env` with real ALE Breakout (marked `slow`) |
| `test_datasets.py` | `load_mnist` against synthetic IDX files |
| `test_packaging.py` | `pyproject.toml` compared with the actual imports and syntax |
| `KNOWN_ISSUES.md` | **Bug report**: all defects found, with location, reproduction and suggested fix |

## Conventions

* **Every test has a docstring** stating the behaviour it checks and, where
  it isn't obvious, how the expected value was derived (for example the hand
  computation of precision/recall, or the theoretical variance of an
  initializer).
* **Independent references.** Expected values come from NumPy, `jax.nn`, hand
  calculations or explicit loops, never by re-running the code under test.
* **Determinism.** Every random draw uses a fixed key or seed. The statistical
  tests in `test_initializers.py` use enough samples (≥ 30 000) that a 5 %
  relative tolerance on the variance is far above the sampling noise.
* **Fakes instead of heavy dependencies.** `DQNTrainer` runs against
  `FakeAtariEnv`, `HoldoutValidator` against recording trainer and evaluator
  stubs, and `load_mnist` against a monkeypatched `dataset_download`.

### Known-bug tests (`known_bug` / strict xfail)

A test that asserts the **correct** behaviour of code that is currently broken
is decorated like this:

```python
@known_bug("BUG-05", "macro false negatives use the wrong formula")
def test_macro_false_negatives_and_scores(): ...
```

`known_bug` is `pytest.mark.xfail(strict=True)` with a reason that points to
`KNOWN_ISSUES.md`. Where the failure mode is known exactly, `raises=` is also
given, so the test only counts as an expected failure for *that* exception.

* While the bug exists, the test is reported as `x` (expected failure) and the
  suite passes.
* When the bug is fixed, the test **XPASSes, and strict mode turns that into a
  failure**. Remove the decorator, and the test becomes a regular regression
  test. Also update `KNOWN_ISSUES.md`.

Some known-bug tests accept more than one valid fix. For example
`test_missing_train_indices` passes if the validator raises `ValueError` *or*
trains on the remaining rows.

### Characterisation tests

A few tests pin down current behaviour that is surprising but arguably
intentional, such as identical weights from the shared default `random_key` and
NaN precision when nothing is predicted positive. Their docstrings say so and
refer to the "Design observations" section of `KNOWN_ISSUES.md`. If you change
that behaviour on purpose, update the test.

## Adding tests

1. Put the test in the `test_<module>.py` file for the module.
2. Write a docstring that says what behaviour is checked and why the expected
   value is correct.
3. Use a fixed `jr.key(...)` or seed. Never depend on global randomness.
4. If you find a bug, add an entry to `KNOWN_ISSUES.md` with the next free ID
   and decorate the test with `known_bug("BUG-xx", "...")`.
