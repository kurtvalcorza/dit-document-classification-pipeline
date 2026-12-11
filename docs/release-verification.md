# Release verification

## Current decision

`tutorials/DIMER_Document_Type_Classification_RVL_CDIP_Workshop.ipynb` remains **Candidate** under DIMER Notebook Specification 2.2. Its default path has one successful hosted execution (Google Colab T4, 2026-09-26, recorded below) on notebook blob `56fb04d9`. The 2026-09-28 review fixes (below) change code cells. The fixed revision (commit `6d2e708`, notebook blob `4b1e9295`) has one successful hosted default-path execution (Google Colab T4, 2026-09-28, recorded below) with outputs identical to the 2026-09-26 run. BYOD and `RUN_ROBUSTNESS=False` have no hosted execution on this revision. The bring-your-own-pages branch (REL12) has no hosted execution yet. Checkpoint redistribution remains `pending-review`, as declared in the notebook, and local tests do not change it. The 2026-10-03 uv isolated environment change (below) produces notebook blob `41fb7b1a` (commit `8ef7fae`), which has one successful hosted default-path execution (Colab CLI sequential execution on a fresh Colab Tesla T4, 2026-10-03, recorded below) with metrics, digests and figures identical to the 2026-09-28 run. The 2026-10-13 review fixes (review round 2026-10-12, below) produce notebook blob `1a5f1514`, and the peer-review follow-up (below) blob `d20171b1` (commit `00739be`). Blob `d20171b1` has one successful hosted default-path execution (Colab CLI sequential execution on a fresh Colab Tesla T4, 2026-10-12, recorded below) with every existing metric, count and digest equal to the 2026-10-03 run; blob `1a5f1514` was not run on its own. The move to transformers 5.20.2 and huggingface-hub 1.32.0 produces the current notebook blob `5dfb480a` (commit `36ffe77`), which has one successful hosted default-path execution (Colab CLI sequential execution on a fresh Colab Tesla T4, 2026-12-11, recorded below) with every printed metric and count equal to the 2026-10-12 run; the runs of earlier blobs are history for it (REL14). BYOD, including a refused input, and `RUN_ROBUSTNESS=False` have no hosted execution on this blob.

## Verification coverage (automatic versus manual)

| Check | How it runs | What it establishes |
|---|---|---|
| `ruff check src tests tools` | CI (`.github/workflows/ci.yml`), every pull request and push to `main` | lint only |
| `pytest` | CI | package validation, metrics and snapshot verification with synthetic fixtures; notebook setup, optional-path and name checks with model doubles; model-card and notebook-metadata conformance |
| `python tools/validate_release_assets.py` | CI | required files, model-card structure against Model Card Specification 1.2, notebook metadata against Notebook Specification 2.2, tutorials registry row, licence HOLD retained |
| Notebook `Run all` with the real model | manual, on a hosted GPU runtime | the default path end to end; recorded as a verification record in this file |
| Bring-your-own-pages branch with the real model | manual, not yet run | REL12 positive and negative BYOD evidence |

CI does not execute the notebook: the default path downloads a 343 MB checkpoint and a public dataset and is meant for a hosted GPU runtime. Static checks and unit tests are not execution evidence (Notebook Specification REL8).

## Local evidence — 2026-09-26

The unchanged baseline was reproduced before editing:

- `RUN_ROBUSTNESS=False` still called `batched_predict`.
- A ZIP with `a/page.png` and `b/page.png` silently retained only the second image.
- A second ZIP extracted into the shared directory retained the first run's unrelated pages.

The fixes change code cells 7, 31, 39 and 42. The 19 code cells parse, cell identities are retained, and the model/data/runtime pins are unchanged. There are no saved execution outputs. Guided explanations and infrastructure-collapse metadata are additional changes.

Run the focused offline checks without loading stale repository-wide test fixtures:

```shell
python -m pytest --noconftest tests/test_notebook_optional_paths.py -q
```

**Observed: 15 passed**, exit 0. These cases execute actual notebook functions/control paths with deterministic model doubles:

- public PEP 440 version matching accepts the exact release with a CUDA local suffix, but rejects mismatched, prerelease and postrelease versions;
- disabled robustness makes zero inference calls and supports a header-only export; enabled robustness runs all five variants;
- duplicate ZIP basenames are rejected and successive extractions have separate directories;
- labelled and unlabelled BYOD complete orchestration through JSON/CSV export with unique filename IDs, input digests and the correct measured/not-measurable verdict;
- duplicate, missing, extra or unknown labels fail before inference.

These tests demonstrate control flow and validation/export behavior. Model doubles do not establish model accuracy, GPU memory suitability, conversion parity or REL12 real-model completion. No dependencies or model weights were installed for this verification.

## Remaining exact-revision gates

1. Record the final commit and notebook Git blob, a fresh supported Colab runtime, device, package versions, clean-start/cache conditions, settings and all warnings. Execute default Run all with unchanged pins, including checkpoint digest verification, local SafeTensors conversion/parity, sample inference, metrics, robustness, galleries and exports. Retain the executed notebook and output digests.
2. Runtime bootstrap uses in-kernel installation and keeps a NumPy 2.x the hosted kernel has already imported. The 2026-09-26 Colab run completed in one `Run all` without a restart. If a future hosted image pre-imports another pinned package, the install cell stops with an instruction to use **Runtime → Restart session**; record any such run as restart-assisted, because it is not evidence of uninterrupted fresh-runtime execution (RUN10).
3. In a separate supported runtime, use authorized representative document-page images. Set `USE_BYOD=True`, `BYOD_PATH` to a staged ZIP/directory/image, and optionally `BYOD_LABELS_PATH` to a CSV with exactly one valid RVL-CDIP label per selected filename. Run the actual converted DiT model through validation, inference, metrics where labelled, and separate `byod_results.json`/`byod_predictions.csv` exports. Inspect identifiers, input digests, model revision and output counts. Keep sample and BYOD conclusions distinct.
4. In a separate negative run, supply either duplicate ZIP basenames or a labels CSV missing one image. Require a clear validation error before inference and retain the invalid input digest and rejection output. Also test an incompatible page image against the published shape limits.
5. Verify both `RUN_ROBUSTNESS` settings in the supported runtime. The disabled path should complete exports and terminal summary without transformed-model inference; the default enabled path must retain the original five-variant comparison. Keep the optional activity exploratory and do not tune on these previously inspected pages.

Do not promote the notebook from static parsing, model-double tests or runtime version checks alone. The release record must identify the exact executed revision and distinguish default, optional, restart-assisted and BYOD runs.


### Colab NumPy setup failure — 2026-09-26

The maintainer-supplied run stopped in setup before model execution: NumPy 2.1.3 was already loaded, while the notebook installed 2.5.3. The [failure record](execution-evidence/2026-09-26/colab-setup-failure.json) records the independently inspected error. The supplemental notebook now pins NumPy 2.1.3, preserving the observed Colab kernel version instead of replacing it. Other model/runtime pins are unchanged; stale-module detection remains enabled. Declared upstream requirements permit 2.1.3 (Transformers and datasets require >=1.17; the closed-set SciPy pin requires >=2.0,<2.8).

A regression executes the real setup prefix against a simulated Colab preloaded NumPy and package installer: it reproduces the original restart error before the fix and completes without a restart after it. This is setup regression evidence, not a full model/Colab rerun. A new hosted Run all is still required to discover any downstream issues. Use a fresh runtime for that rerun; the prior failed session already replaced installed packages.


### Maintainer-supplied successful Colab run — 2026-09-26

The maintainer supplied the [executed notebook](execution-evidence/2026-09-26/DIMER_Document_Type_Classification_RVL_CDIP_Workshop.ipynb) and authorized merging PR #1 (merge commit `22b0686`). The file is archived byte-for-byte, SHA-256 `38a6253e8d60a0fc6532b72cbc2efc99aa70480692aebf8860ef8f3b7e1e01cc`. All 19 code cells have execution counts, 30 saved outputs and zero saved errors. Code-cell sources match commit `9e64856d38250b27ce63ff8b9eab2f311061c7b1`, tutorial blob `56fb04d914c2c7836446801ea27aeffd59b02a09`, apart from Colab-inserted `# @title` lines. Later commits on `main` that touch the notebook (`576dba4` (AI Use Disclosure)) change only markdown cells; its code cells are identical to the executed revision. This evidence commit does not change tutorial code.

Scope: Default path: 320 balanced RVL-CDIP-derived pages over 16 classes, checkpoint digest verification, local SafeTensors conversion and the five-variant robustness comparison. BYOD was not exercised.

Saved runtime: Python 3.13.15, torch 2.14.0+cu130, Transformers 4.57.6, datasets 4.1.1, huggingface_hub 0.36.2, NumPy 2.1.3, CUDA Tesla T4. Execution reaches the final completion summary. The separate exported files were not supplied, so their bytes/digests were not independently inspected. Saved counts run sequentially from 1 to 19; runtime freshness and absence of manual restarts/reruns are not independently established by the artifact.

Results (sample-sanity measures on the built-in data, not general model rankings): Accuracy 0.9531, macro F1 0.9530, top-3 accuracy 0.9938 against random and majority baselines of 0.0625; conversion parity maximum absolute logit difference 0.0 (source checkpoint SHA-256 `1b7a901642c3…`, converted SafeTensors `b9484ea5054b…`). Robustness accuracy: original 0.812, rotate90 0.500, rotate180 0.688, low resolution 0.750, centre crop 0.812.

Status remains **Candidate**. Merge approval and this successful default-path run do not close the optional-path (FULL/BYOD) or REL12 qualification gates, and `metadata.dimer.clean_runtime_evidence` in the notebook stays `pending` as authored (editing it would change the verified blob).


## Review fixes — 2026-09-28

Source: *DiT Document-Type Classification Notebook — Review* of commit `a6e68f44a61f614fff1daaa4f55be0f2ae080bf3`, notebook blob `2c643bf6c780cbb64bfb3c7f5406b2e2bed8cd01` (verdict: Needs revision), with its offline probe bundle. `main` still pointed at the reviewed commit when the fixes started. The notebook has no generator; the fixes are anchored edits to existing cells, so no cell was added, removed or re-ordered and every cell ID is unchanged. Model, dataset and runtime pins are unchanged.

| Finding | Fix | Cells |
|---|---|---|
| DIT-M01 evidence computed but not shown | One page per class (gold labels only) is displayed before classification. A per-class table, weakest recall first, follows the principal metrics. Both galleries are displayed as well as saved. The robustness cell lists every page whose prediction changed and displays one deterministic original/transformed pair, or says that no page changed. BYOD prints a filename-to-prediction table and its output paths. | `18aafd5c`, `e3dd9263`, `3891d68d`, `100a15ce`, `907b911c`; prose `6141ed59`, `772e7bdb`, `3f050f2d`, `1d4d0e0d`, `guided-01` |
| DIT-M02 argmax versus argsort on ties | One helper, `rank_classes`, ranks by descending score with the lower class ID first on ties (column 0 equals `np.argmax`). Predictions, top-3, metrics, class-score ranks, robustness and BYOD all use it. The number of pages with a tied top-1 score is printed and exported. | `b485b2eb`, `a87b58d8`, `3891d68d`, `8be87936`, `907b911c`; prose `44f12e61`, `772e7bdb` |
| DIT-M03 multi-page TIFF silently reduced | `validate_byod_image` reads the frame count and header dimensions before decoding pixels, and rejects multi-frame or animated files with their page count. Phone-camera MPO JPEGs, whose extra frames are previews or depth maps, are classified by their primary image. | `907b911c`, prose `525cb60f` |
| DIT-m01 duplicate CSV headers | Duplicate column names and data rows with the wrong number of fields are rejected before the label mapping is built. | `907b911c`, prose `525cb60f` |
| DIT-m02 fixed-16-class macro F1 on BYOD | The definition is unchanged and now stated. Labelled BYOD prints and exports per-class support, predictions, recall and F1, and `classes_with_support`. A new `byod_class_scores.csv` exports all 16 scores and ranks per page. | `907b911c`, `d60ee8bb`, prose `525cb60f` |
| DIT-m03 provenance and wording | `provenance.json` records `notebook_spec` 2.2, the notebook repository and path, and the evaluation-subset limitations (official-test non-comparability, pre-training overlap, possible fine-tuning overlap). The conclusion prompt asks for the evaluation-subset result, not a held-out result. The dataset is loaded at the full reviewed commit `25b73ea8482e805ef40750464959e910e4579921` instead of resolving the current head and checking a prefix. | `8be87936`, `ca003003`, `guided-03`, metadata `dimer.dataset.revision` |
| DIT-m04 stale error gallery | An error-free run removes an earlier `high_confidence_errors.png`. The export cell lists exactly the files this run wrote, then any other files in the folder separately. | `100a15ce`, `8be87936`, prose `aeb01675` |

The packaged pipeline had the same tie defect (`np.argsort(-row)` in `predict`). It now ranks the logits with the same lower-class-ID rule through a pure-NumPy `rank_classes`, and `DECISION_RULE` states it.

**User-visible changes.** New rejections: multi-frame/animated BYOD images, labels CSVs with duplicate column names or wrong-width rows. New outputs: `byod_class_scores.csv`, a `correct` column in `byod_predictions.csv`, `per_class`, `classes_with_support` and `macro_f1_definition` in labelled `byod_results.json`, `pages_with_tied_top1_score` in `metrics.json`, the `notebook` and `evaluation_limitations` provenance fields. Changed values: `provenance.json` `notebook_spec` is `2.2`; the `input_manifest.json` decision rule states the tie rule; the notebook metadata key `dimer.dataset.revision_prefix` became `dimer.dataset.revision` (full SHA). The dataset cell no longer calls the Hub API to resolve the repository head.

### Offline verification (not clean-runtime evidence)

- **Before the fix, tie divergence under the notebook's pinned NumPy 2.1.3.** For a 16-class float32 vector with two tied maxima, `np.argsort(-v)[0]` disagreed with `np.argmax` for 28 of the 120 class pairs, including email/handwritten (2, 3). The same count was observed under NumPy 2.5.3. This shows the mechanism; it does not show that the recorded DiT run had ties.
- **Regression tests.** `tests/test_notebook_optional_paths.py` executes the notebook's own cells (by cell ID) with model doubles: the tie rule on unique, two-way, all-equal and rank-three ties; BYOD exports agreeing with accuracy on a tie; two-page TIFF rejected before inference, single-page TIFF and two-frame MPO phone JPEG accepted, oversized page rejected; malformed labels-CSV schemas rejected before inference; BYOD prediction and class-support printing; changed-page listing and the before/after display, with and without changes, and with robustness off; gallery display and stale-gallery removal; the pre-classification preview; provenance, wording and dataset-revision checks. Of the 23 new notebook tests, 20 fail on the reviewed notebook; the three that pass there are controls (single-page TIFF and MPO JPEG accepted, oversized page rejected). All 23 pass on the fixed notebook. `tests/test_pipeline.py` covers the package `rank_classes`.
- **CI-equivalent run** (Python 3.12, NumPy 2.5.3, Pillow 11.3.0, pytest 8.4.2, ruff 0.16.6, no torch): `ruff check src tests tools` clean; `pytest` 83 passed (baseline 54); `tools/validate_release_assets.py` passed. The same 83 tests pass under NumPy 2.1.3.
- **Ordered-cell harness.** Every code cell from the sample cell to the terminal summary ran in notebook order on 992 synthetic pages with a deterministic NumPy model double; installation, download, conversion, dataset and model-load cells were replaced by stubs. Journeys: default (31 pages with a tied top-1 score; accuracy recomputed from `predictions.csv` equals the reported accuracy; rank-1 in `class_scores.csv` equals every exported prediction; four displays); error-free rerun of the gallery and export cells (stale error gallery removed); robustness off (three displays, same sample accuracy); labelled BYOD ZIP; unlabelled single image (`not-measurable`); two-page TIFF (rejected). Results were identical under NumPy 2.1.3 and 2.5.3.

Synthetic pages and model doubles establish control flow, displays and exports only. They are not DiT inference, not conversion parity, and not execution on the pinned Colab stack.

### Remaining before promotion

1. A hosted Colab T4 Run all of the fixed revision with default settings, recorded with its commit, notebook blob, runtime and metrics. Compare the metrics with the 2026-09-26 run and report `pages_with_tied_top1_score`; any change in accuracy would come from ties and must be explained.
2. The same run, or a separate one, with `USE_BYOD=True`: a labelled ZIP or directory, a multi-page TIFF (expected rejection) and a malformed labels CSV (expected rejection), with the real converted model (REL12).
3. `RUN_ROBUSTNESS=False` in a hosted run.
4. The observed learner walkthrough that the review lists; it is outside what this repository can record automatically.

Status stays **Candidate**; redistribution stays `pending-review`.

### Maintainer-supplied Colab execution of revision `6d2e708` — 2026-09-28

The maintainer supplied the [executed notebook](execution-evidence/2026-09-28/DIMER_Document_Type_Classification_RVL_CDIP_Workshop_6d2e708.ipynb), archived byte for byte, SHA-256 `3381b0e41c3887538f7a946629e00d7f22faac40fa986746f4595938cf4eba19`. Saved outputs were inspected; execution was not independently repeated.

- **Source match.** All 48 cells have the same IDs, order and source as notebook blob `4b1e9295` at commit `6d2e708`, with no differences at all: no `# @param` toggle was changed and Colab inserted no `# @title` lines.
- **Execution.** The 19 code cells have execution counts 1..19 in order and no saved errors. Runtime freedom from manual restarts is not established by the artifact.
- **Runtime.** Google Colab, Tesla T4 (15.6 GB), Python 3.13.15, torch 2.14.0+cu130, torchvision 0.29.0+cu130, Transformers 4.57.6, datasets 4.1.1, huggingface_hub 0.36.2, NumPy 2.1.3, Pillow 11.3.0. The install cell installed the torch, torchvision, Transformers, huggingface-hub and datasets pins in-kernel and continued without a restart. Peak GPU memory during sample inference: 498,254,848 bytes. Warnings: `HF_TOKEN` secret not available (anonymous Hub access), slow image processor, ignored `reduce_labels` argument.
- **Settings.** Defaults: `RUN_ROBUSTNESS=True`, `USE_BYOD=False`, `RUN_SELECTIVE_CLASSIFICATION=False`.

Results (sample-sanity measures on the built-in data, not general model rankings):

| Measure | 2026-09-26 (blob `56fb04d9`) | 2026-09-28 (blob `4b1e9295`) |
|---|---:|---:|
| Accuracy | 0.9531 | 0.9531 |
| Macro F1 | 0.9530 | 0.9530 |
| Top-3 accuracy | 0.9938 | 0.9938 |
| Pages with a tied top-1 score | not reported | 0 |
| Conversion parity, max abs logit difference | 0.0 | 0.0 |
| Robustness accuracy: original / rotate90 / rotate180 / low resolution / centre crop | 0.812 / 0.500 / 0.688 / 0.750 / 0.812 | 0.812 / 0.500 / 0.688 / 0.750 / 0.812 |

Checkpoint SHA-256 (`1b7a9016…`), converted SafeTensors SHA-256 (`b9484ea5…`), dataset revision `25b73ea8482e805ef40750464959e910e4579921`, sample digest, confusion matrix, strongest confusions, high-confidence-error and lowest-margin lists, robustness pages and terminal summary are text-identical to the 2026-09-26 run once timings are removed. With no tied top-1 scores in this sample, the tie rule does not change any recorded result, as expected.

| Journey | Verdict |
|---|---|
| Default Run all (fresh T4) | **Pass.** Completes to the terminal summary; metrics and model outputs identical to the previous hosted run. |
| DIT-M01 learner view | **Pass.** The one-page-per-class preview, per-class table (weakest recall: scientific report and presentation, 0.850), changed-page table (9 changed rows) with the `rvl-derived-test-0319` rotate90 before/after pair, class gallery and error gallery all render in the saved outputs; captions show full class names. |
| DIT-M02 tie rule | **Pass**, no ties present (`pages_with_tied_top1_score` = 0). |
| DIT-m03 dataset acquisition | **Pass.** The dataset loaded at the full pinned commit without the Hub API head check. |
| DIT-m04 export inventory | **Pass.** The export cell lists exactly the ten files written by this run. The stale-gallery removal path is not exercised (the sample has errors). |
| BYOD (DIT-M01/M02/M03, m01, m02) | Not assessed in this run (`USE_BYOD=False`). |
| `RUN_ROBUSTNESS=False` | Not assessed in this run. |

Still open: a hosted BYOD run with the real model (REL12), including the expected rejections of a multi-page TIFF and a malformed labels CSV; a hosted `RUN_ROBUSTNESS=False` run; the observed learner walkthrough. Status remains **Candidate**; `clean_runtime_evidence` and redistribution status are unchanged.

## 2026-10-03 uv isolated environment

Notebook blob `4b1e9295` (commit `fc43c65`) → `41fb7b1a`. Default path re-run on a fresh Colab T4 on 2026-10-03 (record below); status stays **Candidate**.

- The in-kernel `pip install` and its NumPy workaround are removed. Section 4 downloads a pinned `uv` 0.12.15 wheel (size and SHA-256 checked), builds a CPython 3.12.12 environment with `uv venv --managed-python`, and installs `tools/document-classification-workshop-requirements.lock` with `--require-hashes --only-binary :all:`. Run all needs no restart.
- Download, conversion and parity, dataset loading, sampling, model loading, inference and the robustness transforms run as subprocess stages of the carried file `tools/document_classification_workshop.py` on the environment's Python. Cell `uvcarrier` carries that file and the lock byte for byte and checks their SHA-256; `tools/build_document_classification_workshop_carrier.py --check` keeps it in step with `tools/`. Metrics, tables, galleries, BYOD validation and exports stay in the kernel and need only NumPy and Pillow.
- Pins are unchanged: torch 2.14.0, torchvision 0.29.0, torchaudio 2.11.0, Transformers 4.57.6, safetensors 0.8.0, NumPy 2.1.3, Pillow 11.3.0, huggingface-hub 0.36.2, datasets 4.1.1. The model now runs on CPython 3.12.12; the 2026-09-28 hosted run used the kernel's Python 3.13.15.
- **Linux x86_64 only** (Google Colab, Kaggle, Linux Jupyter). The runtime cell stops on Windows and macOS.
- Offline verification (not clean-runtime evidence): pytest, `ruff check src tests tools`, `tools/validate_release_assets.py` and the carrier `--check`, with model doubles. No real-model run: the environment is Linux x86_64 only. The default results to reproduce are the 2026-09-28 run of blob `4b1e9295` above (accuracy 0.9531, macro F1 0.9530, top-3 0.9938).

### Colab CLI execution of revision `8ef7fae` — 2026-10-03

[Executed notebook](execution-evidence/2026-10-03/DIMER_Document_Type_Classification_RVL_CDIP_Workshop_8ef7fae_colab-cli-t4.ipynb), archived byte for byte, SHA-256 `b2e93f370a8b1f68069d5755ac27a12459d6c77f0baa6aadd90231e31a2a4440`.

- **Executor.** Colab CLI 0.7.4, fresh Colab Tesla T4 (session created for this run and stopped afterwards). The notebook was fetched at the full commit SHA `8ef7fae516b7e5b7900b9177752daaa10babd9cf` and its git blob `41fb7b1aac905820347095f3ce00fa51299450cb` checked before the VM was allocated.
- **Evidence boundary.** CLI sequential execution of the code cells in one kernel, not a browser Run all: forms were not rendered, no upload or download dialog was answered, and only the default path ran. The CLI does not set execution counts; order is evidenced by its `Executing cell k/20` log lines.
- **Source match.** All 50 cells have the same IDs, order and source as blob `41fb7b1a`.
- **Execution.** 20/20 code cells executed in order in one pass, no error outputs, no restart. Wall time 211.8 s including session start and stop.
- **Runtime.** Isolated environment: CPython 3.12.12, torch 2.14.0+cu130, torchvision 0.29.0+cu130, Transformers 4.57.6, datasets 4.1.1, huggingface_hub 0.36.2, NumPy 2.1.3, Pillow 11.3.0, Tesla T4 (15,637,086,208 bytes). Kernel: Python 3.13.15, NumPy 2.1.3, Pillow 11.3.0. Peak GPU memory during sample inference: 498,254,848 bytes (unchanged).
- **Settings.** Defaults: `RUN_ROBUSTNESS=True`, `USE_BYOD=False`, `RUN_SELECTIVE_CLASSIFICATION=False`.

| Measure | 2026-09-28 (blob `4b1e9295`) | 2026-10-03 (blob `41fb7b1a`) |
|---|---:|---:|
| Accuracy | 0.9531 | 0.9531 |
| Macro F1 | 0.9530 | 0.9530 |
| Top-3 accuracy | 0.9938 | 0.9938 |
| Pages with a tied top-1 score | 0 | 0 |
| Conversion parity, max abs logit difference | 0.0 | 0.0 |
| Robustness accuracy: original / rotate90 / rotate180 / low resolution / centre crop | 0.812 / 0.500 / 0.688 / 0.750 / 0.812 | 0.812 / 0.500 / 0.688 / 0.750 / 0.812 |

Output comparison with the 2026-09-28 run (difflib on normalised text outputs, plus embedded figures): checkpoint SHA-256 `1b7a9016…`, converted SafeTensors SHA-256 `b9484ea5…`, dataset revision `25b73ea8…`, sample digest `4ca68814…`, class counts, baselines, confusion and error tables, robustness stability values and terminal summary are text-identical, and all four embedded PNG figures are byte-identical. Differences, all explained by the uv change or by timing: the install cell now reports the carried-file check and the isolated environment build instead of the in-kernel pip install; the runtime line reports Python 3.12.12 (isolated environment) plus a kernel line; `show_source` Markdown displays and the stage-result echoes from `run_stage` (the sample digest is printed once by the stage and once by the kernel; `{'pages': 320, 'batches': 20, …}` and `{'pages': 80, 'batches': 5, …}` stage summaries) are new; the HF_TOKEN vault warning and Hub download progress bars are absent (worker process), while the dataset "Generating split" progress bars now appear; the slow-image-processor and `reduce_labels` warnings repeat per worker stage with the environment's path; `model_load_seconds` and forward timings differ (timing).

| Journey | Verdict |
|---|---|
| Default path (fresh T4, CLI sequential execution) | **Pass.** Completes to the terminal summary; metrics, digests and figures identical to the 2026-09-28 run. No kernel install and no restart. |
| BYOD | Not assessed in this run (`USE_BYOD=False`; the CLI cannot answer an upload). |
| `RUN_ROBUSTNESS=False` | Not assessed in this run. |

#### Recorded executions (uv revision)

| Date | Commit | Notebook blob | Executor | Path | Result | Evidence |
|---|---|---|---|---|---|---|
| 2026-10-03 | `8ef7fae` | `41fb7b1a` | Colab CLI 0.7.4, fresh Colab Tesla T4 | default only, CLI sequential execution (not a browser Run all) | PASS, 20/20 cells; metrics equal to 2026-09-28 | [notebook](execution-evidence/2026-10-03/DIMER_Document_Type_Classification_RVL_CDIP_Workshop_8ef7fae_colab-cli-t4.ipynb) |
| 2026-10-12 | `00739be` | `d20171b1` | Colab CLI 0.7.4, fresh Colab Tesla T4 | default only, CLI sequential execution (not a browser Run all) | PASS, 20/20 cells; existing metrics equal to 2026-10-03 | [notebook](execution-evidence/2026-10-12/DIMER_Document_Type_Classification_RVL_CDIP_Workshop_00739be_colab-cli-t4.ipynb) |
| 2026-12-11 | `36ffe77` | `5dfb480a` (current) | Colab CLI, fresh Colab Tesla T4; Transformers 5.20.2 | default only, CLI sequential execution (not a browser Run all) | PASS, 20/20 cells; printed metrics equal to 2026-10-12 | [notebook](execution-evidence/2026-12-11-36ffe77/DIMER_Document_Type_Classification_RVL_CDIP_Workshop_36ffe77_colab-cli-t4.ipynb) |

Still open: a hosted BYOD run with the real model (REL12), a hosted `RUN_ROBUSTNESS=False` run, and the observed learner walkthrough. Status remains **Candidate**; redistribution stays `pending-review`.

## Review fixes — review round 2026-10-12 (2026-10-13)

The review of commit `8b68d44` (notebook blob `41fb7b1a`) found 1 Major, 6 Minor and 1 Suggestion (DIT2-*). This change fixes DIT2-M1 and DIT2-m1 to m6 and produces notebook blob `1a5f1514`. There is no notebook generator: the cells were edited by a blob-gated, anchor-asserting script kept with the review records, and cell `uvcarrier` was regenerated with `tools/build_document_classification_workshop_carrier.py`. DIT2-S1 (a personal-information sentence about the RVL-CDIP sample pages) is not addressed.

| Finding | Fix | Cells |
|---|---|---|
| DIT2-M1 confusion analysis treats noisy gold labels as truth | Section 13 says every count is out of 20 pages. Section 14 adds a What-to-notice: 1–2-page pairs are anecdotes, and Larson, Lim and Leach (2023, arXiv:2306.12550) estimate about 8.1% RVL-CDIP label noise (quoted, not measured here), so some errors may be label errors. The confusion list prints `k of 20 pages`. Section 18 adds an activity (model error, label error or ambiguous page) with a collapsed sample answer, and the conclusion asks for the count and the label judgement. | `52854116`, `474bc879`, `601e66d3`, `1d4d0e0d`, `guided-03` |
| DIT2-m1 evaluation-source provenance | Section 7 cites the dataset card's derivation notebook and says it was not inspected, states the 1,000-pixel resize, and replaces the official-test remedy with de-duplication against the RVL-CDIP training split. `provenance.json` gains three `evaluation_limitations` entries. | `bd966b5d`, `8cf21741`, `8be87936` |
| DIT2-m2 robustness reporting | The table prints `correct/16` and `unchanged/16` beside each fraction and says what one page is worth; the probe pages already wrong with no transformation are listed. The before/after example now prefers a changed `rotate90` page whose original prediction was correct, then the previous rule, and says whether the original was correct. The terminal summary prints the counts. Display only: `robustness_summary` and `robustness.csv` are unchanged. | `3891d68d`, `3f050f2d`, `guided-01`, `d60ee8bb` |
| DIT2-m3 BYOD refusals and stale exports | Input-rule violations raise `BYODInputError` (a `ValueError`); the BYOD cell catches only that class and prints one `Refused:` line with no traceback. Empty or missing paths, unreadable images or ZIPs and unreadable labels files are refusals too. Earlier `byod_*` exports are removed before validation. Genuine failures still raise. The terminal cell does not require BYOD files after a refusal. `run_stage` no longer prints the streamed log a second time on failure. | `907b911c`, `442373b0`, `d60ee8bb`, `525cb60f`, `guided-04` |
| DIT2-m4 duplicated output | The `sample` and `predict` stages print one labelled line instead of a dict the kernel repeats. Section 6 explains the slow-image-processor message and the `reduce_labels` warning once. Only those two `print` calls changed in `tools/document_classification_workshop.py`; every other function is AST-identical. | stage file, `uvcarrier`, `6fdf13b3` |
| DIT2-m5 template guided text | The opening lists six objectives with observable verbs; the roadmap, success criteria, checkpoint and conclusion name this notebook's single model, baselines, confusion and robustness analyses. | `11007f70`, `guided-00`, `8a55d1c1`, `772e7bdb`, `guided-02`, `guided-03` |
| DIT2-m6 stale declaration | Notebook Specification **2.2 is kept** (repository validator pins it). `metadata.dimer.notebook_kind` is `WORKSHOP`, the opening shows the kind and the canonical use notice, the 2026-10-03 revision entry now records its hosted run, and a 2026-10-13 entry describes this change. | `11007f70`, metadata |

### Offline verification (not clean-runtime evidence)

CI's dependency budget (NumPy 2.5.3, Pillow 11.3.0, packaging, pytest 8.4.2, ruff 0.16.6), CPU only: `ruff check src tests tools` passes; the carrier `--check` and `tools/validate_release_assets.py` pass; pytest 128 passed (baseline 105 passed), including `tests/test_dit2_review_fixes.py`, whose 23 tests all fail on the reviewed revision. The review's acceptance checks report DIT2-M1 and m1–m5 fail before and pass after; DIT2-m6 still fails only on its 2.5 criterion, by instruction. All of this uses model doubles and synthetic pages; no real-model inference ran, because the notebook is Linux x86_64 only.

### Remaining before promotion

- A hosted default-path run of the final blob (`d20171b1` after the follow-up below; REL14). Default metrics are expected to equal the 2026-10-03 run, because no metric-computing code changed.
- A browser BYOD run with one accepted and one refused input (REL12), and a hosted `RUN_ROBUSTNESS=False` run.
- Status remains **Candidate**; redistribution stays `pending-review`.

### Peer-review follow-up (CX1–CX10) — 2026-10-13

A second review of the PR head (`48a31d9`, notebook blob `1a5f1514`) questioned how the guidance interprets the measurements; the calculations were not disputed. This follow-up produces notebook blob `d20171b1`. No existing computed number changes; the additions are displays, export fields and text.

| Item | Change | Cells / files |
|---|---|---|
| CX1 training exposure | Section 7 separates parent-corpus membership (IIT-CDIP), unsupervised pre-training exposure (possible, unverified) and supervised fine-tuning exposure (unknown), and says the pages are not shown to be held out from either stage. The provenance limitation no longer says every page overlaps pre-training, and a `training_exposure` object records the three answers. Limitations and the conclusion prompt match. | `bd966b5d`, `8be87936`, `8cf21741`, `guided-03` |
| CX2 label-noise estimate | Kept as background with its audited population (1,000 pages per class sampled from the RVL-CDIP test split, no confidence interval reported) and the sentence "This estimate cannot be used to correct our accuracy or determine which disagreements are label errors." The ceiling wording is removed; accuracy is read as agreement with the supplied labels. | `601e66d3`, `8be87936`, `8cf21741` |
| CX3 label-review activity | Tentative visual judgements, not label adjudication; options include "another class may fit" and "cannot determine"; short class descriptions; full-resolution page paths; a statement that reviewing selected disagreements cannot estimate overall label noise. | `1d4d0e0d`, `guided-03` |
| CX4 crop probe | Center crop is described and labelled as a partial-page probe (about 64% of the area kept, enlarged by preprocessing, label possibly no longer observable), separate from orientation and degradation probes; the table gains a probe-kind column. | `c0ca8456`, `3891d68d` |
| CX5 paired outcomes | "Shows nothing" replaced by "no change in binary correctness"; a paired-outcome table per variant (correct→wrong, wrong→correct, wrong→other wrong, unchanged) from existing predictions; the before/after pair is labelled as outcome-selected. | `3f050f2d`, `3891d68d` |
| CX6 reference values | Random top-3 (3/16) and majority macro F1 (1/136) are computed and printed after the existing baseline code, exported under `metrics.json` `reference_values`, and used in the guidance and terminal summary. | `8a55d1c1`, `bbc5b89f`, `772e7bdb`, `8be87936`, `d60ee8bb`, `guided-02`, `11007f70` |
| CX7 byte digest | `source_bytes_sha256` keeps its name; `sample_manifest_fields` documents that it hashes a PNG re-encoded in RGB when the dataset returns decoded images, and each manifest row gains `rgb_png_sha256`. | `8be87936` |
| CX8 label mapping | The `dataset` stage checks the dataset's label names against the notebook's class order (it stops on a mismatch) and records them, the full-split per-class counts and whether the image feature decodes; provenance exports them. Only `stage_dataset` changed in the stage file. | `tools/document_classification_workshop.py`, `uvcarrier`, `8be87936` |
| CX9 selective classification | Called an exploratory selective-classification analysis, not calibration; a threshold picked on these pages needs independent evaluation. | `ae1644b2` |
| CX10 summaries | The terminal summary leads with counts (`k/320 pages`) and three decimals. | `d60ee8bb` |

Offline verification (not clean-runtime evidence): ruff, the carrier `--check` and the validator pass; pytest 135 passed (128 before this follow-up). The wording tests are labelled as wording checks. The 11 new or revised tests fail on `48a31d9`. The review's acceptance checks are unchanged from the previous head (DIT2-M1 and m1–m5 pass; DIT2-m6 fails only on its 2.5 criterion).

Remaining before promotion: a hosted default-path run of blob `d20171b1` (REL14), a browser BYOD run with one accepted and one refused input (REL12), and a hosted `RUN_ROBUSTNESS=False` run. Status remains **Candidate**.

### Colab CLI execution of revision `00739be` — 2026-10-12

[Executed notebook](execution-evidence/2026-10-12/DIMER_Document_Type_Classification_RVL_CDIP_Workshop_00739be_colab-cli-t4.ipynb), archived byte for byte, SHA-256 `19bba9066ee0736e768b696ba79547227dfb9e04d90db389b96812773a9eef47`.

- **Executor.** Colab CLI 0.7.4, fresh Colab Tesla T4 (session `suite-dit-00739be-d823`, created for this run and stopped afterwards; started 2026-10-12 21:09 UTC, finished 21:13 UTC). The notebook was fetched at the full commit SHA `00739beba93cbaf0d24b207f5cbe3dd77908bff8` and its git blob `d20171b192b6c4fbb086eaba34e0ed868291e5fb` checked before the VM was allocated.
- **Evidence boundary.** CLI sequential execution of the code cells in one kernel, not a browser Run all: forms were not rendered, no upload or download dialog was answered, and only the default path ran. The CLI does not set execution counts; order is evidenced by its `Executing cell k/20` log lines.
- **Source match.** All 50 cells have the same IDs, order and source as blob `d20171b1`.
- **Execution.** 20/20 code cells executed in order in one pass, no error outputs, no restart. Wall time 239.1 s including session start and stop.
- **Runtime.** Isolated environment: CPython 3.12.12, torch 2.14.0+cu130, torchvision 0.29.0+cu130, Transformers 4.57.6, datasets 4.1.1, huggingface_hub 0.36.2, NumPy 2.1.3, Pillow 11.3.0, Tesla T4 (15,637,086,208 bytes). Kernel: Python 3.13.15, NumPy 2.1.3, Pillow 11.3.0. Peak GPU memory during sample inference: 498,254,848 bytes (unchanged). Warnings: the slow-image-processor notice and the `reduce_labels` `UserWarning`, both explained in Section 6.
- **Settings.** Defaults: `RUN_ROBUSTNESS=True`, `USE_BYOD=False`, `RUN_SELECTIVE_CLASSIFICATION=False`.

Comparison with the 2026-10-03 run of blob `41fb7b1a` (normalised printed output, line by line). Every existing number is equal:

| Measure | 2026-10-03 (blob `41fb7b1a`) | 2026-10-12 (blob `d20171b1`) |
|---|---:|---:|
| Accuracy | 0.953125 (305/320) | 0.953125 (305/320) |
| Macro F1 | 0.9530115891276032 | 0.9530115891276032 |
| Top-3 accuracy | 0.99375 (318/320) | 0.99375 (318/320) |
| Pages with a tied top-1 score | 0 | 0 |
| Sample digest | `4ca6881427c4…` | `4ca6881427c4…` |
| Conversion parity, max abs logit difference | 0.0 | 0.0 |
| Per-class table, confusion pairs and counts | — | identical |
| Robustness accuracy: original / rotate90 / rotate180 / low resolution / centre crop | 0.812 / 0.500 / 0.688 / 0.750 / 0.812 | 0.812 / 0.500 / 0.688 / 0.750 / 0.812 |
| Robustness stability | 1.000 / 0.625 / 0.875 / 0.938 / 1.000 | 1.000 / 0.625 / 0.875 / 0.938 / 1.000 |

The only differing printed lines are the changes this PR makes: the `dataset`, `sample` and `predict` stages print one labelled line (the dataset line confirms that the label names match the class order, 62 test rows per class); the new reference values (random top-3 0.1875, majority macro F1 0.00735); confusion pairs printed as `k of 20 pages`; the robustness table with `correct/16`, `unchanged/16` and probe-kind columns, the three probe pages already wrong at baseline and the paired-outcome table (rotate90 5 correct→wrong, 1 wrong→other wrong; rotate180 2 correct→wrong; low resolution 1 correct→wrong; centre crop none); the before/after example `rvl-derived-test-0141` (advertisement, original prediction correct) instead of `0319`, as the new selection rule specifies; and the counts-first terminal summary at three decimals. Model load and forward timings differ (0.55 s vs 0.62 s; 2.86 s vs 3.09 s), as expected between runtimes. The BYOD refusal handler was not exercised (`USE_BYOD=False`).

| Journey | Verdict |
|---|---|
| Default path (fresh T4, CLI sequential execution) | **Pass.** Completes to the terminal summary; every existing metric, count and digest equals the 2026-10-03 run; the PR's additive outputs render. |
| BYOD (accepted and refused input) | Not assessed (CLI): `USE_BYOD=False`, and the CLI cannot answer an upload. |
| `RUN_ROBUSTNESS=False` | Not assessed (CLI). |
| Browser Run all, forms and galleries as rendered in a browser | Not assessed (CLI). |

Status remains **Candidate**. Still open: a browser BYOD run with one accepted and one refused input (REL12) and a hosted `RUN_ROBUSTNESS=False` run.

### Colab CLI execution of revision `36ffe77` — 2026-12-11 (transformers 5.20.2)

[Executed notebook](execution-evidence/2026-12-11-36ffe77/DIMER_Document_Type_Classification_RVL_CDIP_Workshop_36ffe77_colab-cli-t4.ipynb), archived byte for byte, SHA-256 `6353612cd5b5a637d3ca258f9b0fab443132c505c8581eea22b17aaa1ce8652b`; [`exec.log`](execution-evidence/2026-12-11-36ffe77/exec.log) SHA-256 `b7b72b01153a1a9d6cde2580db5f40d27624a24961df2772a3bf29c233f56a29` and [`run_summary.json`](execution-evidence/2026-12-11-36ffe77/run_summary.json) SHA-256 `aae00db7c58561dbe1904242a3446c1535dbad3b1cce607f3f40f7a7c4cc71c0`, also byte copies.

- **Subject.** Commit `36ffe77322fac534357c863d2f9ef627c8f586cf` (branch `deps/transformers-5.20.2`), notebook blob `5dfb480ab74776e0d0ac1c7e20d92209603bc940`, the current blob. It moves the isolated environment from Transformers 4.57.6 to 5.20.2 and huggingface_hub from 0.36.2 to 1.32.0, and carries the stage file that loads the 4.x-named checkpoint and checks the converted snapshot. The runs of `d20171b1` and earlier blobs are history for it (REL14).
- **Executor.** Colab CLI (`colab exec -f`; CLI version not recorded in the evidence files), fresh Colab Tesla T4 (session `suite-dit-36ffe77-d823`, created for this run and stopped afterwards; started 2026-12-11 06:44:07 UTC).
- **Evidence boundary.** CLI sequential execution of the code cells in one kernel, not a browser Run all: forms were not rendered, no upload or download dialog was answered, and only the default path ran. The CLI does not set execution counts; order is evidenced by its `Executing cell k/20` log lines.
- **Source match.** All 50 cells have the same IDs, order and source as blob `5dfb480a`.
- **Execution.** 20/20 code cells executed in order in one pass, no error outputs, no restart. Wall time 263.2 s including session start and stop.
- **Runtime.** Isolated environment: CPython 3.12.12, torch 2.14.0+cu130, torchvision 0.29.0+cu130, Transformers 5.20.2, datasets 4.1.1, huggingface_hub 1.32.0, NumPy 2.1.3, Pillow 13.0.0, Tesla T4 (15,637,086,208 bytes). Kernel: Python 3.13.18, NumPy 2.4.6, Pillow 13.0.0. Peak GPU memory during sample inference: 478,888,960 bytes (498,254,848 in the 2026-10-12 run).
- **Settings.** Defaults: `RUN_ROBUSTNESS=True`, `USE_BYOD=False`, `RUN_SELECTIVE_CLASSIFICATION=False`.

Comparison with the 2026-10-12 run of blob `d20171b1` under Transformers 4.57.6 (every printed line at full length, after removing timings, memory figures, paths and load or download messages). Every other printed number is equal; the only lines that differ are the two that list the isolated and kernel package versions:

| Measure | 2026-10-12 (blob `d20171b1`, 4.57.6) | 2026-12-11 (blob `5dfb480a`, 5.20.2) |
|---|---:|---:|
| Accuracy | 0.953125 (305/320) | 0.953125 (305/320) |
| Macro F1 | 0.9530115891276032 | 0.9530115891276032 |
| Top-3 accuracy | 0.99375 (318/320) | 0.99375 (318/320) |
| Pages with a tied top-1 score | 0 | 0 |
| Sample digest | `4ca6881427c4…` | `4ca6881427c4…` |
| Conversion parity, max abs logit difference | 0.0 | 0.0 |
| Robustness accuracy: original / rotate90 / rotate180 / low resolution / centre crop | 0.812 / 0.500 / 0.688 / 0.750 / 0.812 | 0.812 / 0.500 / 0.688 / 0.750 / 0.812 |
| Robustness stability | 1.000 / 0.625 / 0.875 / 0.938 / 1.000 | 1.000 / 0.625 / 0.875 / 0.938 / 1.000 |

The embedded figures were not compared.

| Journey | Verdict |
|---|---|
| Default path (fresh T4, CLI sequential execution) | **Pass.** Completes to the terminal summary; every printed metric and count equals the 2026-10-12 run. |
| BYOD (accepted and refused input) | Not assessed under Transformers 5.20.2: `USE_BYOD=False`, and no scripted refusal was run for this blob. |
| `RUN_ROBUSTNESS=False` | Not assessed. |
| Browser Run all, forms and galleries as rendered in a browser | Not assessed (CLI). |

Status remains **Candidate**; redistribution stays `pending-review`. Still open: a browser BYOD run with one accepted and one refused input (REL12) and a hosted `RUN_ROBUSTNESS=False` run.
