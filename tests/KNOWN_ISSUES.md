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

| ID | Status | Severity | Location | Issue | Test |
|----|--------|----------|----------|-------|------|
| – | – | – | – | No open bugs. BUG-22 (`RNN` returned only the last time step, so RNN layers could not be stacked) is fixed: `RNN` now returns `(B, T, H)` and `LastStep` selects the last step. | – |

---

## Details

There are no open bugs at the moment.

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
5. **`Pytree` internals** (resolved in `938e03e`: annotations, `cls.__new__`,
   freezing and `replace` are now used and tested in `test_pytree.py`). `_pytree_fields = tp.Tuple[str, ...]` (`pytree.py:60-61`)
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
