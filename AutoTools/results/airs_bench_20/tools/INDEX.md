# Tools Index

Import as `from tools import <module>` (run with `PYTHONPATH=.`). Every module is
CWD-robust; prefer these over re-writing throwaway loading/scoring scripts.
Several are runnable directly: `python -m tools.dataset_io <data_dir>`, `python -m tools.envprobe <data_dir>`,
`python -m tools.submit <submission.csv>`.

## dataset_io.py — uniform, bounded task-data access (no column hardcoding)
- Two tiers: `split_meta/describe/brief/peek` = metadata only (milliseconds on a 1.6 GB arrow split); `load_split/load_task(limit=N)` = rows. Fixes `cd /tmp` path loss and `Split not found` (error lists available splits).
- `from tools import dataset_io as dio`: `dio.brief(data_dir)`, `dio.describe(data_dir)`, `dio.split_meta("train")`, `dio.split_rows("test")`, `dio.peek("train", n=5)`, `dio.load_task(limit=200)`, `dio.available_splits()`, `dio.detect_columns(train, test) -> {label,id,text_cols,n_classes,list_cols,label_is_list}`, `dio.as_text(df, cols)`, `dio.is_list_col(s)`, `dio.to_float_matrix(df, cols) -> (matrix, kept, skipped)`, `dio.subset(n)`.
- NOT for remote HF hub downloads or writing outputs (use `submit`). Never `.nunique()`/`.to_numpy()` an array column (time-series/graph tasks): check `detect_columns()["list_cols"]` and use `to_float_matrix`.

## envprobe.py — one-shot environment / data readiness probe
- Reports lib versions, GPU, offline-cached HF models, which `Trainer`/`from_pretrained` kwargs exist in *this* transformers build, plus a metadata-only data brief (rows, MB, list/array cols, detected roles).
- `from tools import envprobe`: `envprobe.safe_env(**extra)` (sets `HF_HUB_OFFLINE=1` in-process), `envprobe.report(data_dir) -> str`, `envprobe.probe(data_dir) -> dict`, `envprobe.check_dataset(data_dir)`, `envprobe.cached_hf_models(limit)`.
- NOT a trainer or downloader; ~5 s (imports torch/transformers) so call it once, never in a per-item loop.

## llmvote.py — resumable parallel majority-vote LLM predictions
- Parallel self-consistency with atomic per-item persistence, resume after timeout, tie→greedy fallback, and self-scoring on labelled rows.
- `from tools import llmvote`: `call = llmvote.llm_call_fn(prompt_fn, parse_fn, system=..., schema=..., max_tokens=...)` builds `call(item, temperature)`; `recs = llmvote.vote_predict(items, call, k=3, out_path="preds.jsonl", workers=8)`; `llmvote.flat_answers(recs)`; `llmvote.evaluate(recs, gold)`; `llmvote.refine(recs, call, items, flags=[...], extra_samples=1)`.
- NOT for single-call tasks, or for building submission files (pair with `submit`).

## submit.py — write + validate `submission.csv`
- Writes next to `data/` (never CWD-guess), infers the expected header (existing file > template > train label), checks row count vs test split (cheap `split_rows`, no full load), and rejects NaN / constant / off-domain columns.
- `from tools import submit`: `submit.guess_header(data_dir, test_df=None)`, `submit.submission_path()`, `submit.write_submission(preds, header=None, test_df=None, label_values=None) -> {"path","rows","header","ok",...}`, `submit.validate_submission(path=None, test_df=None, label_values=None) -> {"ok":bool,"issues":[...],"rows","header","prediction_counts"}`.
- NOT for computing/improving predictions; always run `validate_submission` before finishing. Multi-column submissions are flagged (some multi-answer tasks legitimately need them) — verify against the task scaffold, don't blindly trust "ok".

## textclf.py — seconds-fast TF-IDF / linear text baseline
- Cross-validated configs (`word-lr`, `word-nb`, `char-lr`) answering: any signal in the text? raw or inverted direction? Plus a ready `fit_predict`.
- `from tools import textclf`: `rep = textclf.cv_baseline(texts, y, n_splits=5, configs=None)`; `print(textclf.format_report(rep))`; `preds = textclf.fit_predict(texts_tr, y, texts_te, config="word-lr", direction="raw")` (+ `submit.write_submission(preds)` = a valid baseline submission in <60 s).
- NOT for transformer fine-tuning, image/numeric-array-only tasks (`detect_columns()["text_cols"] == []`), or tiny label counts (<2 per class / >20 classes).
