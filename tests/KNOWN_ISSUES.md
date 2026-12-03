# LaNN: known issues found during test development

This report comes from a full read of the `lann/` package (commit `bdaf18a`).
Every finding was reproduced. **No library code was changed.** The fixes below
are only suggestions.

Each numbered bug has at least one test in `tests/` that asserts the **correct**
behaviour, marked with `known_bug("BUG-xx", ...)`, which is a strict `xfail`
(see `tests/README.md`). When a bug is fixed, its test starts to XPASS and the
suite fails until the marker is removed.

Severity: **High** gives wrong results or crashes in normal use. **Medium**
gives wrong results or crashes in plausible but less common use. **Low** is an
edge case, robustness or hygiene issue.

## Summary

| ID | Severity | Location | Issue | Test |
|----|----------|----------|-------|------|
| BUG-01 | High | `initializers.py:118` | `glorot_normal(truncate=True)` always raises (typo `'trancated_normal'`) | `test_initializers.py::TestNormalVariance::test_glorot_truncated_normal` |
| BUG-02 | High | `initializers.py:107` | Uniform initializers sample `U(0, L)` instead of `U(-L, L)` | `test_initializers.py::TestUniform::test_zero_mean_symmetric_and_correct_variance` |
| BUG-03 | Medium | `functions.py:9,27` | `max_pool(strides=None)` crashes although `None` is the default | `test_functions.py::TestMaxPool::test_strides_none_is_supported` |
| BUG-04 | High | `metrics.py:184-200` | `PrecisionRecallFMeasure` (binary and macro) overwrites counts on each update instead of accumulating | `test_metrics.py::TestPrecisionRecallFMeasureBinary::test_accumulates_across_updates` |
| BUG-05 | High | `metrics.py:180` | Wrong false-negative formula for macro averaging | `test_metrics.py::TestPrecisionRecallFMeasureMulticlass::test_macro_false_negatives_and_scores` |
| BUG-06 | Medium | `metrics.py:224,233` | F-beta uses `beta` instead of `beta**2` in the denominator | `test_metrics.py::TestPrecisionRecallFMeasureBinary::test_f_beta` |
| BUG-07 | Medium | `metrics.py:128-132` (and `167-170`) | Binary logits `(n,1)` with labels `(n,)` broadcast silently to `(n,n)` | `test_metrics.py::TestAccuracy::test_binary_with_flat_labels_is_correct_or_rejected` |
| BUG-08 | Low | `metrics.py:74-91` | `Metrics` has no `merge`/`reduce`; `reset` logs through the init logger | `test_metrics.py::TestMetricsCollection::test_merge` |
| BUG-09 | Medium | `trainer.py:55` | `PrintEpochCallback` crashes when the trainer has no metric | `test_trainer.py::TestPrintEpochCallback::test_epoch_end_without_metric` |
| BUG-10 | Low | `trainer.py:151-166` | Dataset smaller than `batch_size` runs 0 steps and reports a NaN loss | `test_trainer.py::TestSupervisedTrainer::test_dataset_smaller_than_batch` |
| BUG-11 | High (latent) | `trainer.py:272-283` | DQN: `continue` skips the termination check while the replay buffer warms up | `test_trainer.py::TestDQNTrainerTraining::test_short_episodes_during_warmup` |
| BUG-12 | Medium | `trainer.py:286-287` | `DQNTrainer` calls callbacks as functions, not as `Callback` objects | `test_trainer.py::TestDQNTrainerTraining::test_supports_callback_objects` |
| BUG-13 | High | `validator.py:46-47,67` | `val_indices` and `test_indices` without `train_indices` silently train on nothing | `test_validator.py::test_missing_train_indices` |
| BUG-14 | Low | `reinforcement_learning.py:42,126-134` | `ReplayBuffer` with `capacity <= stack_size`: `sample()` never returns | `test_reinforcement_learning.py::TestReplayBufferWraparound::test_tiny_capacity_rejected_or_sample_terminates` |
| BUG-15 | Medium | `pytree.py:9-32,62-77` | `static_field(default=...)` is never applied; flattening then raises `KeyError` | `test_pytree.py::TestKnownLimitations::test_static_field_default_is_applied` |
| BUG-16 | Low | `pytree.py:51-52` | Attributes added after `__init__` are silently lost by flatten/unflatten | `test_pytree.py::TestKnownLimitations::test_attribute_added_after_init_survives_tree_map` |
| BUG-17 | Low | `pytree.py:22-23` | `static_field` changes the caller's `metadata` dict | `test_pytree.py::TestStaticField::test_does_not_mutate_caller_metadata` |
| BUG-18 | Low | `utils.py:6` | `dot_dict` raises `KeyError` instead of `AttributeError` | `test_utils.py::test_missing_attribute_raises_attribute_error` |
| BUG-19 | Medium | `pyproject.toml`, `trainer.py:56` | Undeclared dependencies; `requires-python >=3.8` while the code needs 3.12 | `test_packaging.py::test_all_imported_packages_declared`, `::test_requires_python_matches_syntax` |
| BUG-20 | Low | `initializers.py:50-67` | Invalid escape sequences (`\m`) in a non-raw docstring | `test_packaging.py::test_no_syntax_warnings` |
| BUG-21 | Medium | `trainer.py:138`, `evaluator.py:32` | The trainer does not reset its metric before epoch 0, so stale counts (e.g. from an evaluator sharing the instance) contaminate epoch-0 scores | `test_trainer.py::TestSupervisedTrainer::test_metric_reset_before_first_epoch` |

---

## Details

### BUG-01: `glorot_normal(truncate=True)` always fails
`initializers.py:118` passes `'trancated_normal'` (misspelled) to
`scaled_variance`. The error only appears when the initializer is *called*:
`ValueError: Unknown distribution trancated_normal`. The same logic in
`he_normal` (line 131) is spelled correctly.

*Suggested fix:* `'truncated_normal'`.

### BUG-02: uniform variance scaling is biased and has a quarter of the target variance
`initializers.py:107`: `jr.uniform(random_key, shape, dtype=dtype) * jnp.sqrt(3 * scale)`.
`jr.uniform` samples from `[0, 1)` by default, so weights come from `U(0, L)`
with `L = sqrt(3*scale)`. Their mean is `L/2` instead of 0 and their variance
is `L²/12 = scale/4` instead of `scale`. All weights are non-negative.
Measured with `he_uniform` on a (300, 200) array: mean 0.071, min ≥ 0.
`glorot_uniform` and `he_uniform` are both affected.

*Suggested fix:* `jr.uniform(key, shape, dtype, minval=-L, maxval=L)`.

### BUG-03: `max_pool` crashes when `strides` is omitted
`functions.max_pool` declares `strides: Sequence[int] | None = None`, but line 27
runs `tuple(strides)`, which raises `TypeError: 'NoneType' object is not iterable`.
The `MaxPool` module always passes strides, so the crash only affects direct
calls to the function.

*Suggested fix:* treat `None` as `window_size` (the Keras/Flax convention) or as all ones.

### BUG-04: precision, recall and F only count the last batch (binary and macro)
For `num_classes == 2` (lines 184-188) and for macro averaging (lines 195-200),
`update` *assigns* `self.true_positives = tp`, and likewise for FP and FN. Micro
averaging (lines 192-194) adds to the counts. `SupervisedTrainer` calls `update`
once per mini-batch, so the per-epoch scores reported during training reflect
only the **last batch** of the epoch. Two updates with (2 TP) then (1 FP) leave
`(TP, FP, FN) = (0, 1, 0)`.

*Suggested fix:* use `+=` in both branches (`reset` already zeroes the counters).

### BUG-05: wrong false negatives for macro averaging
Line 180: `fn = sum(incorrect & classification_not_c)`. This counts samples that
were misclassified *and not predicted as c*, which includes errors between two
other classes. The false negatives for class c are samples whose **label** is c
but whose prediction is not: `sum((y == c) & (classification != c))`. In the
binary case the two expressions agree, so only macro averaging (`num_classes > 2`)
is affected.

Example with 4 samples and 3 classes: predictions `[0,1,2,1]`, labels `[0,1,2,2]`.
Only the last sample is wrong (label 2, predicted 1). FN is a per-class vector
(one count for each of classes 0, 1, 2), so it has 3 elements, not 4:

| class c | correct FN (label = c, predicted ≠ c) | current code (wrong and predicted ≠ c) |
|---|---|---|
| 0 | 0 | **1**: the class 1/2 mix-up is wrongly counted against class 0 |
| 1 | 0 | 0 |
| 2 | 1 | 1 |

So the code gives FN = `[1,0,1]` instead of `[0,0,1]`.

### BUG-06: the F-beta formula is wrong for beta ≠ 1
Lines 224 and 233 compute `(1+β²)PR / (β·P + R)`. The correct denominator is
`β²·P + R`. The default `beta=1` hides the bug. With P = 0.5, R = 1/3 and β = 2,
the code returns 0.625 instead of 0.357.

### BUG-07: labels shaped `(n,)` with single-output logits give silently wrong scores
`Accuracy.update` computes `classification == y` with `classification` of shape
`(n, 1)` (binary case). If `y` has shape `(n,)` the comparison broadcasts to an
`(n, n)` matrix. Predictions `[1, 1]` against labels `[1, 0]` report accuracy
**1.0** instead of 0.5. The docstring and a TODO mention the `(n, 1)` requirement,
but nothing enforces it. `PrecisionRecallFMeasure` has the same problem, and so
do one-hot labels in the multi-class case.

*Suggested fix:* reshape `y` to the shape of `classification` (or squeeze both),
or assert matching shapes.

### BUG-08: `Metrics` collection is incomplete
`Metrics` inherits `merge()`/`reduce()` from `Metric`, which raise
`NotImplementedError`, so a collection cannot be used where single metrics
can (for example sharded training). Also, `Metrics.reset` (line 89) logs through
`log_metrics_init`, which leaves `log_metrics_reset` unused.

### BUG-09: `PrintEpochCallback` requires a metric
`trainer.py:55` iterates `callback_state.metric.items()`. With
`SupervisedTrainer(metric=None)` (the default), `metric` is `None` and the
callback raises `AttributeError` at the end of the first epoch.

### BUG-10: dataset smaller than `batch_size`
`n_batches = x.shape[0] // batch_size` is 0, so no step runs, and then
`average_loss = accumulated_loss / train_state.step` is `0/0 = NaN`. The NaN is
passed to the callbacks and logged without any error or warning. A metric's
`compute()` also divides 0 by 0.

### BUG-11: the DQN loop can step a finished environment
```python
state = replay_buffer.add_step(...)
if len(replay_buffer) < batch_size:
    continue                       # <- skips the check below
...
if terminated or truncated:
    break
```
While the buffer holds fewer than `batch_size` transitions, an episode that
ends is never noticed, and `environment.step` is called on a finished episode.
Gymnasium treats this as undefined behaviour. With Breakout and
`batch_size=32` this rarely shows up because the first episode is usually
longer than 32 steps, but environments with short episodes, or a larger batch
size, hit it. The test uses a fake environment that raises when this happens.

*Suggested fix:* check termination before the warm-up `continue`, or guard only
the training call.

### BUG-12: `DQNTrainer` callbacks are incompatible with `Trainer` callbacks
`Trainer.__init__` stores `callbacks: list[Callback]`, and `SupervisedTrainer`
calls the `on_*` hooks. `DQNTrainer` instead calls
`callback(self.model, epoch, loss_value, total_reward, total_step_counter)`
(lines 286-287), so passing a `Callback` object raises
`TypeError: 'Recorder' object is not callable`. Plain functions work, as in
`examples/rl_breakout.py`. The hooks `_on_train_begin` and the others are never
used by `DQNTrainer`.

### BUG-13: `HoldoutValidator` with partial indices trains on nothing
If `val_indices` and `test_indices` are given but `train_indices` is not, the
first branch (lines 46-47) accepts the call, and line 67 evaluates
`x[None]`, which **adds an axis** (shape `(1, n, ...)`) instead of selecting
rows. The trainer then sees a "dataset" of one sample, `n // batch_size == 0`
batches run, the untrained model is returned, and the train scores are computed
on the reshaped full dataset. No error is raised.

*Suggested fix:* raise `ValueError` unless all three index sets are given, or use
the complement of val/test as the training set.

### BUG-14: `ReplayBuffer` accepts capacities that make sampling impossible
When the buffer is full, `_is_valid` excludes the `stack_size - 1` slots after
the write head, and the head itself is never valid. With
`capacity <= stack_size` every slot is excluded, while `num_transitions > 0`
lets `sample()` pass its emptiness check, so the
`while len(chosen) < sample_size` loop never ends. The test uses a 3-second
alarm to detect the hang.

*Suggested fix:* in `__init__`, require `capacity > stack_size`, preferably with
a margin.

### BUG-15: `static_field` defaults are never applied
`Pytree` subclasses are not dataclasses, so `x: int = static_field(default=3)`
leaves the `Field` object as the class attribute. Unless `__init__` assigns
`self.x`, reading `obj.x` returns the `Field` object, and
`jax.tree.flatten(obj)` raises `KeyError: 'x'` because `_flatten` reads every
static field from `vars(obj)`. The `default`, `default_factory`, `init` and
`repr` parameters of `static_field` have no effect.

### BUG-16: attributes created after construction are lost
`PytreeMeta.__call__` freezes `_pytree_fields` from `vars(obj)` right after
`__init__`. An attribute assigned later is neither a child nor static, so it
disappears after any `tree_map`, `jit` or `grad` round trip, without warning. No
current library class does this, but it is an easy trap for subclasses, such as
a metric that creates a counter lazily in `update`.

### BUG-17: `static_field` changes its argument
`metadata['static'] = True` writes into the dict the caller passed in. Use
`metadata = {**metadata, 'static': True}`.

### BUG-18: `dot_dict` breaks the attribute protocol
`__getattr__ = dict.__getitem__` raises `KeyError` for missing names.
`hasattr(d, 'x')` and `getattr(d, 'x', default)` then raise instead of returning
`False` or the default. This also breaks libraries that probe for optional
attributes. The class is currently unused inside `lann` and is used only by
`examples/test_dot_dict.py`.

### BUG-19: packaging metadata does not match the code
* **a)** `pyproject.toml` declares only `jax` and `numpy`, but the package
  imports `optax` (trainer), `gymnasium` and `ale_py` (trainer,
  reinforcement_learning) and `kagglehub` (datasets). A clean `pip install lann`
  followed by `import lann.trainer` fails. (`mlflow` and `sklearn` are used only
  by the examples.)
* **b)** `requires-python = ">=3.8"`, but `trainer.py:56` nests `'` quotes inside
  an f-string delimited by `'` (PEP 701, Python 3.12+). Several modules also
  evaluate `X | None` annotations at definition time (3.10+) and use `dict[...]`
  / `list[...]` (3.9+). Older interpreters fail with a `SyntaxError` or
  `TypeError` on import.

### BUG-20: invalid escape sequences in a docstring
The docstring of `_compute_fans` (`initializers.py:51-67`) contains `\m` in
`$$\mbox{...}$$` and is not a raw string. Python 3.12+ emits `SyntaxWarning`
(visible in this suite's output), and future versions will raise a
`SyntaxError`. Make it a raw string `r"""..."""`, as the outer docstring is.

### BUG-21: stale metric state leaks into the first training epoch
`SupervisedTrainer.train` starts with `metric = self.metric` (line 138) and
calls `metric.reset()` only *between* epochs (line 178). Metrics are updated
in place when used eagerly. `SupervisedEvaluator.evaluate` runs
`self.metric.reset().update(...)` on its own instance, so a metric that already
holds counts starts epoch 0 with them. This happens, for example, when the
same `Accuracy()` instance is given to the evaluator and the trainer, as a
`HoldoutValidator` user might do. Reproduction: after evaluating 100 correct
samples, a 10-sample epoch with 0 correct reports accuracy 100/110 = 0.909
instead of 0.0.

*Suggested fix:* `metric = self.metric.reset()` (or a fresh copy) before the
epoch loop. Making `update`/`reset` return new objects instead of mutating
`self` would remove this whole class of problems.

---

## Design observations (not covered by known-bug tests)

These are not strictly bugs. They are pitfalls or quality issues worth
knowing about.

1. **Shared default PRNG keys.** `random_key=jr.key(0)` is evaluated once, when
   the function is defined (`modules.py:72,146,168`, `trainer.py:115`,
   `validator.py:43`). Every `Linear`/`Conv`/`LSTMCell` built without an explicit
   key has *identical* initial weights. `test_modules.py::TestLinear::test_default_random_key_is_shared`
   documents this behaviour.
2. **Heavy imports for supervised use.** `lann.trainer` imports `gymnasium` and
   `lann.reinforcement_learning`, which imports `ale_py` and registers all ALE
   environments. `lann.validator` imports `lann.trainer`. Supervised users
   therefore need the whole Atari stack. Moving `DQNTrainer` into its own module
   would avoid this.
3. **Metrics mutate themselves outside `jit`.** `update`/`reset` assign to
   `self` and return `self`. Inside `jit` this is harmless, because the
   object is a fresh copy. Eagerly, it causes hidden shared state (see
   BUG-21).
4. **`jax.debug.callback` on hot paths** (`activation.sigmoid`, `Conv.__call__`,
   `Accuracy.update`, `PrecisionRecallFMeasure.update`, `Metrics.__init__/reset`,
   the trainer). Each call is a host round trip, even when debug logging is
   disabled, which adds overhead to every jitted step. An LSTM calls `sigmoid`
   three times per time step.
5. **`Pytree` internals.** `_pytree_fields = tp.Tuple[str, ...]` (`pytree.py:60-61`)
   assigns typing objects as *values* rather than annotations.
   `PytreeMeta.__call__` has a no-op `try/finally: pass`, calls
   `object.__new__(cls, *args, **kwargs)`, and so bypasses any custom `__new__`.
6. **Precision/recall divide by zero.** If no positives are predicted or none
   are present, precision or recall is `0/0 = NaN` (there is no `zero_division`
   option). `test_metrics.py::...::test_no_positive_predictions_gives_nan_precision`
   documents this behaviour.
7. **Float32 sample counter.** `Accuracy.num_total` is float32, which counts
   exactly only up to 2²⁴ ≈ 16.7 M samples per accumulation period.
8. **`DQNTrainer` is Atari-specific and has leftovers.** It requires
   `environment.unwrapped.ale.lives()` and `info['lives']`. The
   `summary_writer` argument and the `step_count` loop variable are unused.
   The trainer returns nothing, and the trained model is in `trainer.model`.
9. **Misplaced docstrings.** The string literals placed *before* `DQNTrainer`
   (`trainer.py:186`), `Replay`/`ReplayBuffer` and its methods
   (`reinforcement_learning.py:10,33,62,108`) are bare expressions, not
   `__doc__`, so Sphinx autodoc will not show them.
10. **Small items.** `Module.describe()` is a placeholder that prints `'test'`
    (`modules.py:26`). The `sigmoid` comment says `1/(1+e^x)` but should say
    `1/(1+e^-x)`. `make_env` uses `print` instead of the logger. `load_mnist`
    does not check the IDX magic numbers. `SupervisedTrainer.train` re-creates
    and re-jits `_train_step` on every call.
