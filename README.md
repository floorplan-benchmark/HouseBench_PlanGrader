<div align="center">

<img src="assets/housebench_hero.png" alt="HouseBench — Would you live in a generated floor plan?" width="100%">

# HouseBench PlanGrader

<p>
  <a href="https://arxiv.org/abs/2612.01873"><img src="https://img.shields.io/badge/arXiv-2612.01873-b31b1b?style=flat&labelColor=f3f4f6&logo=arxiv&logoColor=b31b1b" alt="arXiv: 2612.01873"></a>
  <a href="https://housebench.qinsizhong.com/"><img src="https://img.shields.io/badge/Website-HouseBench-2563eb?style=flat&labelColor=f3f4f6&logo=googlechrome&logoColor=2563eb" alt="HouseBench Website"></a>
  <a href="https://huggingface.co/datasets/nixuygnay/HouseBench_Taskbooks"><img src="assets/badge_hf_dataset.svg" alt="Hugging Face Dataset: HouseBench_Taskbooks"></a>
  <a href="https://youtu.be/RUr1Ji75U7U"><img src="https://img.shields.io/badge/YouTube-Video-ff0000?style=flat&labelColor=f3f4f6&logo=youtube&logoColor=ff0000" alt="YouTube Video"></a>
</p>

**Multi-dimensional geometric and MLLM-as-a-judge evaluation for generated 2D residential floor plans.**

<p>
  <a href="#overview">Overview</a> &nbsp;&middot;&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;&middot;&nbsp;
  <a href="#evaluation-dimensions">Dimensions</a> &nbsp;&middot;&nbsp;
  <a href="#subjective-mllm-review">MLLM Review</a> &nbsp;&middot;&nbsp;
  <a href="#usage">Usage</a> &nbsp;&middot;&nbsp;
  <a href="#input--output-reference">Reference</a> &nbsp;&middot;&nbsp;
  <a href="#development">Development</a> &nbsp;&middot;&nbsp;
  <a href="#citation">Citation</a>
</p>

</div>

---

## Overview

**HouseBench PlanGrader** evaluates generated 2D vector floor plans across six dimensions (`D1–D6`), combining exact planar geometry metrics with an optional blind MLLM-as-a-judge defect review (`D3–D6`) that pinpoints each spatial flaw and its deduction.

<p align="center">
  <img src="assets/overview.png" alt="Overview of HouseBench and PlanGrader" width="100%">
</p>

- **Exact & deterministic core** — Planar geometry (Shapely/GEOS), continuous-clearance navigation, and single-threaded OR-Tools CP-SAT room matching.
- **Blind MLLM-as-a-judge (bring your own API key)** — Optional holistic defect review on `D3–D6` over anonymized PNG plans + vector briefs via any OpenAI-compatible API (OpenAI, OpenRouter, Gemini, DeepSeek, vLLM, Ollama); no API keys are bundled.
- **Modular & submission-ready** — Evaluates `submission.zip` archives, unpacked folders, or standalone JSONs; runs `D3–D6` without tasks or GT, enables `D2` with tasks, and `D1` with GT.

---

## Quickstart

### Install

Requires **Python 3.10+**, **Shapely >= 2.1.0**, and **OR-Tools >= 9.9**.

```bash
git clone https://github.com/floorplan-benchmark/HouseBench_PlanGrader.git
cd HouseBench_PlanGrader
pip install -r requirements.txt
pip install -e . --no-deps
```

### Run the bundled example

Test immediately on [`examples/synthetic_apartment/`](examples/synthetic_apartment/) (no API key required for objective mode):

```bash
# Objective quality only (D3-D6, no task or GT needed)
plangrader evaluate \
  --generated examples/synthetic_apartment/generated.json \
  --out ./eval_out/standalone

# Full objective evaluation with task brief and ground truth (D1-D6)
plangrader evaluate \
  --generated examples/synthetic_apartment/generated.json \
  --task examples/synthetic_apartment/task.json \
  --gt examples/synthetic_apartment/gt.json \
  --out ./eval_out/full
```

```text
Case: synthetic_001  (status: completed, mode: objective_only, openings: doors_windows)
  D1:  4.74 / 5.00  (0.9481)  [complete]
  D2:  5.00 / 5.00  (1.0000)  [complete]
  D3:  5.00 / 5.00  (1.0000)  [complete]
  D4:  4.32 / 5.00  (0.8648)  [complete]
  D5:  5.00 / 5.00  (1.0000)  [complete]
  D6:  5.00 / 5.00  (1.0000)  [complete]
Objective Quality Mean (D2, D3, D4, D5, D6): 4.86 / 5.00 (0.9730)
```

---

## Evaluation Dimensions

Each applicable dimension reports a normalized score in `[0, 1]` and a 5-point score (`0–5`). Overall quality averages applicable spatial quality dimensions (`D2–D6`), keeping ground-truth similarity (`D1`) separate. With `--subjective`, each of `D3–D6` averages its applicable objective metrics `O1..OK` with one blind MLLM review score `S`: `s = 5 / (K + 1) * (sum(O_k) + S)`.

| ID | Dimension | Objective Criteria | MLLM Review (`S`) | Active When |
| :--- | :--- | :--- | :---: | :--- |
| **D1** | **Ground-Truth Fidelity** | Semantic IoU (`O1`), Graph Edit Similarity (`O2`), RGB-SSIM (`O3`), Panoptic Quality (`O4`) | &mdash; | `--gt` provided |
| **D2** | **Requirement Satisfaction** | Count F1 (`O1`), Area (`O2`), Position (`O3–O4`), Adjacency (`O5`), Outline (`O6`), Entrance (`O7`) | &mdash; | `--task` / `--tasks` provided |
| **D3** | **Room Rationality** | Minimum area & relative caps (`O1`), certified clear-width coverage (`O2`) | Optional | Always |
| **D4** | **Spatial Organization** | Functional adjacency (`O1`), public-zone coherence (`O2`), bedroom visual privacy (`O3`) | Optional | Always (`O3` requires doors) |
| **D5** | **Circulation & Accessibility** | Continuous-disk reachability (`O1`, `r = 0.30 m`), daily-life circulation tasks (`O2`) | Optional | `doors` or `doors_windows` |
| **D6** | **Daylight & Ventilation** | Window-to-floor ratio proxy (`O1`), natural ventilation opening ratio (`O2`) | Optional | `doors_windows` |

<details>
<summary><strong>Detailed sub-metric definitions (D1–D6)</strong></summary>

- **D1 (`D1_gt_fidelity/`)** — `O1`: mean of Macro- and Micro-IoU over 12 semantic classes; `O2`: CP-SAT room-graph edit similarity; `O3`: whole-layout RGB-SSIM on a GT-derived metric canvas; `O4`: instance Panoptic Quality at `IoU > 0.5`. Unrecognized room labels (`unknown`) incur false-positive penalties with zero GT credit.
- **D2 (`D2_requirement_satisfaction/`)** — Uses a single frozen one-to-one CP-SAT room matching (`preprocessing/matching.py`) scoped to the declared `input_condition` / `used_task_fields`: `O1` count F1, `O2` area accuracy, `O3` 3&times;3 absolute sector, `O4` pairwise relative direction, `O5` spatial / typed door-or-open adjacency, `O6` outline IoU, `O7` entrance IoU (`0.05 m` tolerance).
- **D3 (`D3_room_rationality/`)** — `O1`: functional minimum area thresholds and relative caps; `O2`: certified clear-width coverage (`Bedroom >= 1.8 m`, `Kitchen >= 1.5 m`, others `>= 1.0 m`). Layouts with fewer than 2 valid rooms score `0.0`.
- **D4 (`D4_spatial_organization/`)** — `O1`: residential support adjacency; `O2`: living/public zone continuity; `O3`: bedroom visual privacy exposure through interior doors from entry-connected public zones (`not_applicable` when `opening_category == "none"`).
- **D5 (`D5_circulation_accessibility/`)** — `O1`: exact continuous-disk reachability from the front entry (`r = 0.30 m`) via constrained Delaunay triangulation; `O2`: independent daily-life circulation tasks without crossing private rooms.
- **D6 (`D6_daylight_ventilation/`)** — `O1`: window-to-floor ratio proxy (`1/7` reference, including glazed balcony transmission); `O2`: effective openable area ratio (`5%` habitable/sanitary, `10%` kitchen) via optimal aperture allocation.

</details>

---

## Subjective MLLM Review

Enable the full paper protocol (objective metrics + blind MLLM defect review on `D3–D6`) by supplying your own API key via environment variables or a local `.env` file (see [`.env.example`](.env.example)). PlanGrader never bundles, logs, or writes API keys to disk.

### How it works

1. **Strict blind isolation** — The judge sees only an anonymized PNG rendering (`layout.png`) and anonymized metric vector brief (`U01..`, `O01..`), never the model name, `case_id`, ground truth, or objective scores.
2. **Structured defect list** — The model returns strict JSON listing independent defects with `location`, `deduction` (`1` = minor usability flaw, `2` = major functional defect), and a one-sentence `reason`.
3. **Deterministic scoring** — For a dwelling with `N` applicable rooms, `M = min(10, 2N)` and `S = max(0, M - sum(d_j)) / M`. Whole-dwelling gate failures (`< 2` valid rooms, broken dwelling body, unusable front entrance in `D5`) skip the API call and score `0.0` deterministically.

### Provider setup & CLI

Works out of the box with any OpenAI-compatible multimodal endpoint (`--judge-api-style chat_completions` or `responses`):

```bash
# OpenAI (Chat Completions or Responses API)
export OPENAI_API_KEY="sk-..."
plangrader evaluate \
  --generated examples/synthetic_apartment/generated.json \
  --task examples/synthetic_apartment/task.json \
  --out ./eval_out/full_mllm \
  --subjective \
  --judge-model gpt-5

# OpenAI-compatible providers (OpenRouter, Gemini, DeepSeek, etc.)
export PLANGRADER_API_KEY="..."
plangrader evaluate \
  --generated examples/synthetic_apartment/generated.json \
  --out ./eval_out/custom_provider \
  --subjective \
  --judge-model google/gemini-2.5-pro \
  --judge-base-url https://openrouter.ai/api/v1

# Local multimodal server (vLLM / SGLang / Ollama — no API key needed on localhost)
plangrader evaluate \
  --generated examples/synthetic_apartment/generated.json \
  --out ./eval_out/local_vlm \
  --subjective \
  --judge-model qwen2.5-vl \
  --judge-base-url http://127.0.0.1:8000/v1
```

You can also load credentials from a gitignored `.env` file with `--env-file .env`, point to a custom env var with `--judge-api-key-env MY_KEY`, or pass `--judge-response-format json_object` (or `none`) for providers that do not support strict `json_schema` structured outputs.

<details>
<summary><strong>Decoupled workflow (prepare blind bundle &rarr; external/human review &rarr; validate)</strong></summary>

```bash
# 1. Build a sealed anonymous bundle (layout.png, brief.json, prompt.txt, bundle.json)
python -m subjective_evaluation prepare \
  --dimension D3 \
  --units ./eval_out/full/D3/units.json \
  --objective ./eval_out/full/D3/objective/objective.json \
  --output ./review_bundle/D3

# 2. Call an OpenAI-compatible judge on the bundle (or inspect prompt.txt & layout.png manually)
python -m subjective_evaluation judge \
  --bundle ./review_bundle/D3/bundle.json \
  --model gpt-5 \
  --output ./review_bundle/D3/judged

# 3. Validate any manual/external review JSON and render an HTML defect report
python -m subjective_evaluation validate \
  --bundle ./review_bundle/D3/bundle.json \
  --review ./manual_review.json \
  --reviewer architect_01 \
  --reviewer-type human \
  --output ./review_bundle/D3/validated.json
```

</details>

---

## Usage

### 1. Evaluate a HouseBench submission (`submission.zip`)

```bash
plangrader evaluate \
  --submission /path/to/submission.zip \
  --tasks /path/to/housebench-planexam.zip \
  --out ./eval_out/my_model \
  --workers 4
```

Add `--subjective --judge-model <model>` to run the full objective + MLLM evaluation across the batch. Failed cases (`"has_design": false`) are recorded as `missing_generated` without invoking the judge; `summary.json` reports both the evaluated-case mean and the zero-filled leaderboard mean across all cases.

### 2. Evaluate custom vector floor plans

Place one metric 2D JSON per plan in `my_plans/*.json` (or `my_plans/<case_id>/generated.json`):

```bash
# Intrinsic quality only (D3-D6)
plangrader evaluate \
  --submission /path/to/my_plans \
  --out ./eval_out/quality \
  --workers 4

# Add D1 ground-truth fidelity with a matching GT folder
plangrader evaluate \
  --submission /path/to/my_plans \
  --gt /path/to/my_gt_plans \
  --out ./eval_out/with_gt \
  --workers 4
```

Use `--dimensions D2,D3,D4` or `--case-ids id_1 id_2` to evaluate a subset.

### 3. Python API

```python
from plangrader import JudgeConfig, evaluate_case, evaluate_submission

if __name__ == "__main__":
    # Objective-only single layout (file path or Python dict)
    res = evaluate_case(
        "examples/synthetic_apartment/generated.json",
        task="examples/synthetic_apartment/task.json",
        gt="examples/synthetic_apartment/gt.json",
        output_dir="./eval_out/api_single",
    )
    print(res["objective_overall_0_5"])

    # Full evaluation with MLLM judge (reads OPENAI_API_KEY / PLANGRADER_API_KEY from env)
    full = evaluate_case(
        "examples/synthetic_apartment/generated.json",
        task="examples/synthetic_apartment/task.json",
        output_dir="./eval_out/api_full",
        subjective=True,
        judge=JudgeConfig(model="gpt-5"),
    )
    print(full["overall_0_5"], full["dimensions"]["D3"]["subjective_review"]["issues"])

    # Batch ZIP or folder (guard with __main__ when workers > 1)
    batch = evaluate_submission(
        "/path/to/submission.zip",
        tasks_path="/path/to/housebench-planexam.zip",
        output_dir="./eval_out/api_batch",
        workers=4,
    )
    print(batch["dimension_summary"])
```

---

## Input & Output Reference

All geometries use **metric 2D coordinates (`m`)** with `x` right, `y` down, and north `[0, -1]`. `plangrader/adapter.py` automatically handles both `net_room_interior` and `wall_centerline` area bases, derives thick-wall aperture cuts when `wall_occupancy` is present, and normalizes common room aliases.

<details>
<summary><strong>Generated layout schema (<code>generated.json</code>)</strong></summary>

```json
{
  "case_id": "sample_001",
  "coordinates": { "unit": "m", "x": "right", "y": "down", "area_basis": "net_room_interior" },
  "opening_category": "doors_windows",
  "outline": { "type": "Polygon", "coordinates": [[[0.0, 0.0], [8.0, 0.0], [8.0, 6.0], [0.0, 6.0], [0.0, 0.0]]] },
  "entrance": { "opening_id": "O_entry", "segment": [[1.0, 0.0], [2.0, 0.0]] },
  "rooms": [
    { "id": "R01", "type": "LivingRoom", "geometry": { "type": "Polygon", "coordinates": [[[...]]] } }
  ],
  "walls": [
    { "id": "W01", "room_ids": ["R01", "R02"], "start": [5.0, 0.0], "end": [5.0, 3.5], "thickness_m": 0.16 }
  ],
  "wall_occupancy": { "type": "Polygon", "coordinates": [[[...]]] },
  "openings": [
    { "id": "O_entry", "kind": "door", "role": "entry", "room_ids": ["R01"], "segment": [[1.0, 0.0], [2.0, 0.0]], "width_m": 1.0 }
  ]
}
```

`walls`, `wall_occupancy`, `outline`, `openings`, and `entrance` are optional when not generated. If `opening_category` is omitted, it is inferred from `openings` (`none`, `doors`, or `doors_windows`).

</details>

<details>
<summary><strong>Task brief (<code>task.json</code>) &amp; ground truth (<code>gt.json</code>)</strong></summary>

Supports full HouseBench task briefs as well as minimal custom task JSONs with any subset of constraints:

```json
{
  "task_id": "sample_001",
  "rooms": [
    { "id": "R01", "type": "LivingRoom", "area_m2": 17.5, "absolute": "northwest" },
    { "id": "R02", "type": "Bedroom", "area_m2": 10.5, "absolute": "northeast" }
  ],
  "adjacent": [["R01", "R02"]],
  "relative": [{ "subject": "R01", "object": "R02", "relation": "left" }],
  "outline": { "type": "Polygon", "coordinates": [[[0, 0], [8, 0], [8, 6], [0, 6], [0, 0]]] },
  "entrance": { "segment": [[1.0, 0.0], [2.0, 0.0]] }
}
```

`gt.json` uses the same layout schema as `generated.json` (see [`examples/synthetic_apartment/gt.json`](examples/synthetic_apartment/gt.json)).

</details>

<details>
<summary><strong>Submission archive (<code>submission.zip</code>) &amp; leaderboard tracks</strong></summary>

```text
submission.zip
├── manifest.json
└── cases/<case_id>/
    ├── generated.json
    └── run_log.json          # required for Board 1/2/3 submissions
```

```json
{
  "model": "my_floorplan_generator",
  "input_condition": "board3_outline_and_rooms",
  "opening_category": "doors_windows",
  "cases": [
    {
      "case_id": "benchmark_264",
      "status": "completed",
      "has_design": true,
      "generated": "cases/benchmark_264/generated.json",
      "run_log": "cases/benchmark_264/run_log.json"
    }
  ]
}
```

Track scoping for `D2`:
- **`board1_graph_only`**: Non-empty `used_task_fields` with room/relation fields; `outline` and `entrance` disallowed.
- **`board2_outline_only`**: Strictly evaluates `outline` (`O6`) and `entrance` (`O7`); room/relation fields disallowed.
- **`board3_outline_and_rooms`**: Non-empty `used_task_fields` including `outline` and at least one room/relation field.
- **Custom / standalone** (no `input_condition`): Evaluates all fields in `task.json`, optionally filtered by `used_task_fields`.

</details>

<details>
<summary><strong>Canonical room labels &amp; accepted aliases</strong></summary>

| Canonical Label | Accepted Aliases (case-insensitive) |
| :--- | :--- |
| `LivingRoom` | `living`, `living_room`, `living room`, `lounge`, `family_room` |
| `Bedroom` | `bedroom`, `masterroom`, `master_room`, `secondroom`, `guestroom`, `childroom`, `master_bedroom`, `common_room` |
| `Kitchen` | `kitchen`, `cooking`, `kitchen_open`, `kitchenette` |
| `Bathroom` | `bathroom`, `bath`, `bath_shower`, `toilet`, `wc`, `washroom` |
| `DiningRoom` | `dining`, `dining_room`, `alcove` |
| `Balcony` | `balcony`, `terrace` |
| `StudyRoom` | `study`, `study_room`, `office` |
| `Storage` | `storage`, `closet`, `closet_walkin`, `walk-in`, `wall-in` |
| `Utility` | `utility`, `equipment`, `technical`, `technical_room` |
| `Corridor` | `corridor`, `hallway`, `hall` |
| `Entrance` | `entrance`, `entry`, `entry_lobby`, `foyer` |
| `Laundry` | `laundry`, `laundry_room` |
| `LivingDining` | `living_dining`, `livingdining` |
| `LivingDiningKitchen` | `living_dining_kitchen`, `livingdiningkitchen`, `ldk` |
| `unknown` | `other`, `unknown`, or any unrecognized label |

</details>

<details>
<summary><strong>Output structure &amp; CLI flags</strong></summary>

```text
eval_out/
├── summary.json              # Aggregate means, status counts, and case summaries
├── scores.csv                # Flat table (1 row per case)
└── cases/<case_id>/
    ├── case_summary.json     # Normalized D1-D6 scores + overall mean
    ├── matching.json         # Frozen CP-SAT room matching
    └── D1/ ... D6/           # Objective artifacts + optional subjective/ (layout.png, brief.json, validated.json, report.html)
```

```bash
plangrader evaluate (--submission PATH | --generated FILE) --out DIR [OPTIONS]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--submission PATH` | &mdash; | Batch input: `submission.zip`, unpacked submission directory, or folder of JSONs |
| `--generated FILE` | &mdash; | Single-case `generated.json` file |
| `--tasks, --task PATH` | `None` | Optional task brief JSON / archive / directory (enables `D2`) |
| `--gt PATH` | `None` | Optional ground-truth JSON / archive / directory (enables `D1`) |
| `--out DIR` | *required* | New or empty output directory |
| `--overwrite` | `False` | Overwrite an existing non-empty output directory |
| `--dimensions LIST` | `D1..D6` | Comma-separated subset (e.g., `D3,D4,D5,D6`) |
| `--input-condition NAME` | `None` | Single-file `D2` track (`board1_graph_only`, `board2_outline_only`, `board3_outline_and_rooms`) |
| `--used-task-fields LIST` | `None` | Comma-separated task fields used in single-file mode |
| `--case-ids ID [ID ...]` | `None` | Restrict batch run to specific `case_id` values |
| `--workers N` | `1` | Parallel worker processes for batch evaluation |
| `--subjective` | `False` | Enable blind MLLM review for `D3–D6` and combine with objective metrics |
| `--judge-model MODEL` | `$PLANGRADER_MODEL` | Judge model name (fallback: `$OPENAI_MODEL`) |
| `--judge-base-url URL` | OpenAI API | OpenAI-compatible API base URL (fallback: `$PLANGRADER_BASE_URL`, `$OPENAI_BASE_URL`) |
| `--judge-api-style STYLE` | `chat_completions` | Wire format: `chat_completions` or `responses` |
| `--judge-response-format MODE` | `json_schema` | Chat Completions format: `json_schema`, `json_object`, or `none` |
| `--judge-api-key-env VAR` | `PLANGRADER_API_KEY` | Env var holding the API key (fallback: `OPENAI_API_KEY`) |
| `--judge-reasoning-effort` | `None` | Optional reasoning effort (`low`, `medium`, `high`) |
| `--judge-temperature NUM` | `None` | Optional sampling temperature |
| `--judge-timeout SEC` | `600` | HTTP timeout per judge request |
| `--env-file PATH` | `None` | Optional `.env` file for judge credentials and defaults |
| `--json` | `False` | Print full summary JSON to stdout |

Exits with `0` when all requested dimensions complete or are `not_applicable`, and `2` on validation or evaluation errors.

</details>

---

## Development

```text
HouseBench_PlanGrader/
├── plangrader/                    # CLI, schema adapter, and batch runner
├── preprocessing/                 # Geometry rules, CP-SAT matching, frozen packets
├── subjective_evaluation/         # Blind MLLM judge, English prompts, anonymous renderer, scoring
├── D1_gt_fidelity/ ... D6_daylight_ventilation/   # Dimension evaluators
├── examples/                      # Bundled synthetic floor plan example
└── tests/                         # End-to-end, subjective (offline mocked), and repo hygiene tests
```

Run the test suite (fully offline, no API key needed):

```bash
pip install -e ".[test]"
pytest -v
```

---

## Citation

If PlanGrader or HouseBench helps your research, please cite the paper ([arXiv:2612.01873](https://arxiv.org/abs/2612.01873)):

```bibtex
@article{housebench2026,
  title   = {HouseBench: Would You Live in a Generated Floor Plan?},
  author  = {Yang, Yuxin and Qin, Sizhong and Zhuang, Wenjun and Cai, Qing and Liao, Wenjie and Lu, Xinzheng},
  journal = {arXiv preprint arXiv:2612.01873},
  year    = {2026}
}
```

---

## License

Released under the [MIT License](LICENSE).
