# Tools Index — `PYTHONPATH=.` from the TASK ROOT; ML python `.venv-mle/bin/python`; absolute paths (root = parent of `data/`).

## `tools/safety.py` — CALL FIRST: valid submission in seconds
- `python -m tools.safety go` = overview + bounded quick model -> valid csv; `ensure(summary=True)` (~1s fill); `baseline(budget_s=90, max_rows=20000)` -> `Result(.ok,.method,.cv,.fallback)`.

## `tools/submission.py` — build, verify, FINALIZE a valid submission
- `contract, validate, write, repair, clean_probs, out_path`; CLI `verify|contract|repair|finalize` (exit 1 = invalid), `out=`/`path=`/`data=` aliases. Fixes NaN/clip/ids/realign — never hand-roll `to_csv` without ids.
- Target kind (prob vs plain number) comes from the task metric (`dataio.metric_kind`): rmse/mae targets are NEVER clipped to [0,1], log_loss/auc ones are; unknown/empty templates stay permissive. `finalize(data_dir)` = end-of-run gate; `validate` is shape-only, so treat its `DEGENERATE ...` warnings as failures.

## `tools/predaudit.py` — degenerate-prediction guard (uniform/zero rows)
- `audit_array(preds, name, labels=None)` -> `Audit(.ok,.degenerate,.flags)`: NaN, constant, all-zero rows, near-uniform (`log_loss` ~ln K), single-class collapse, hard 0/1, OOF worse than uniform/base-rate.
- `scan((dir,...), data_dir='data')` / `python -m tools.predaudit [dir ...]` audits `oof*/test*/pred*.npy` + `submission*.csv` near the root, exit 1 = degenerate; read-only.

## `tools/blend.py` — metric-aware OOF/test blend -> submission
- `discover((dir,...))` -> `{tag: (oof.npy, test.npy)}`; `blend(oofs, tests, y, metric='auto', rounds=25)` -> `(weights, blended_test, info)`: log-space + temperature, greedy Caruana.
- `run(data_dir='data', dirs=('.','oof','work','preds'))` / `python -m tools.blend` = discover+blend+write validated csv -> `BlendResult(.ok,.cv,.weights)`; never rank-average for `log_loss`.

## `tools/dataio.py` — resolve + inspect `data/`
- `summarize, load_tables, find_sample, find_file, archives, extract, spec, metric_kind, archive_sample`; CLI `python -m tools.dataio data` = run FIRST. Bounded (`budget_s=8`); prints `!! WRONG DATA DIR` + the real dir and a `[spec]` line (metric, thresholds).
- `spec(data_dir)` = harness `spec.json` (`metric`, `target_cols`, `pass_threshold`, `tier`); `metric_kind` -> `'prob'|'num'|None`. Train role also matches `labels.csv`; templates packed in a zip are reported as `archive::member` (`archive_sample`). Not for reading archive members — use `media`/`extract`.

## `tools/arrays.py` — features for `.npz`/`.npy` (`x`=(N,C,T) or (N,D))
- `frame(data_dir, max_rows=20000)` -> `(train, test)`: per-channel stats (mean/std/min/max/first/last/roughness) + FFT bands, label = sample target col, test rows aligned to ids; CLI `python -m tools.arrays`. Not for csv.

## `tools/media.py` — image/audio folder or .zip/.tar features
- `audio_frame(src, n_max=4000, budget_s=30)` = 37 spectral cols/clip; `image_frame(src, n_max=1200, budget_s=30)` = 91 colour cols; `probe(src)` = family; rows carry `key`+`rel`. Not for CNNs.

## `tools/runner.py` — capped runs + safe process control
- `check('pipeline.py')` compiles only; `run('pipeline.py', timeout=600)` = ML python, unbuffered, tees `pipeline.log`, group-kill on timeout -> `Result(.ok,.returncode,.seconds,.timed_out,.running,.tail)`; never blocks past the shell timeout/`BTLS_DEADLINE`.
- `stop('pipeline.py')`/`procs` = safe ps/kill, never kills yourself (CLI `python -m tools.runner stop ./ft.py`); `wait_for(["oof.npy"], proc_pattern='pipeline.py', timeout=60)` replaces `sleep 55; grep/tail`.

## `tools/envprobe.py` — locate workspace/tools/ML python
- `report(root='.')` prints cwd/task root/`data/`/ML python/caches; `search('*.py', roots=['.'], max_depth=4, time_budget=3.0)` = depth-limited find; CLI `python -m tools.envprobe report|search`; never `roots=['/']`.

## Conventions
- Keep row order + sample cols (ids too); probs finite in `[0,1]`; booleans `True/False`. Never `pkill -f pipeline.py` (kills your own shell, rc=-15): use `runner stop`; no `sleep N; tail`: use `runner.wait_for`.
- Confirm the TASK ROOT (`dataio.summarize`, no `!! WRONG`); never `cd /home/coder/btls` (stale `data/`).
- Finish line: `safety go` -> save `oof_<tag>.npy`/`test_<tag>.npy` -> improve -> `blend` -> `submission finalize` -> `verify` exit 0 -> `predaudit` exit 0 (zero-row/uniform = run died: refit).
