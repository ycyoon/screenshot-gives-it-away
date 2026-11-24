# The Screenshot Gives It Away

Code and derived results for the paper **"The Screenshot Gives It Away: Auditing Action-Time Leakage in Human GUI
Interaction Datasets"** (Yeo-Chan Yoon, Jeju National University).

Datasets of human GUI interaction pair each logged action with a screenshot. When the screenshot is captured at the
moment of the action, hover styling or the rendered mouse cursor can mark the element the user is about to act on.
This repository contains:

- a dataset-agnostic **paired leak audit** (`src/sightrec/leakprobe.py`) that compares how well pixel appearance alone
  locates the acted-on element on the action-time screenshot and on an earlier screenshot of the same page;
- the audits of OPeRA, WebLINX, AgentNet and Multimodal-Mind2Web;
- the model-level tests (vision-language models on WebLINX next-click prediction and on OPeRA click prediction);
- the OPeRA case study of what screenshots add to click prediction once the leak is removed;
- all derived metrics reported in the paper (`results/`) and the lists of selected decisions, demonstrations and
  frames (`selections/`).

Raw data are **not** redistributed. Download them from the original releases (below).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.11
pip install -r requirements.txt
source env.sh                                           # sets PYTHONPATH=src and allocator/thread settings
```

GPU: the vision-language model runs use one GPU with at least 24 GB (2B to 12B models) or two 80 GB GPUs for the 32B
model (`--max_memory 0:36GiB,1:36GiB`). The leak audit itself runs on CPU.

## Data

Place the data under `data/raw/` (paths are relative to the repository root):

| Dataset | Source | Licence | Local path |
|---|---|---|---|
| OPeRA (filtered and full releases) | `NEU-HAI/OPeRA` on Hugging Face, revision `6f26a2c5cc69084f1714e39db9776e61791344d6` | CC BY 4.0 | `data/raw/opera/` |
| WebLINX | `McGill-NLP/WebLINX-full` on Hugging Face; download the demonstrations listed in `selections/weblinx_demos_*.txt` with `scripts/31b_weblinx_download.py` | CC BY-NC-SA 4.0 | `data/raw/weblinx/` |
| AgentNet | `xlangai/AgentNet` on Hugging Face; the sampled steps are listed in `selections/agentnet_*_steps.json` | MIT | `data/raw/agentnet/` |
| Multimodal-Mind2Web | `osunlp/Multimodal-Mind2Web` on Hugging Face, files `test_task-00000` and `test_website-00000` | see dataset card | `data/raw/mind2web_mm/` |

Model revisions are pinned in the scripts (Qwen3-VL 2B/4B/8B/32B, Qwen2.5-VL 3B/7B, OpenCUA-7B, Gemma-3-12B-it).

## Pipeline

| Step | Scripts | Output |
|---|---|---|
| OPeRA decisions, candidates and user split | `01`–`05`, `09` | `data/processed/` |
| Pre-action screens and their visibility | `11`, `12`, `04` (OCR) | `selections/opera_preaction_screens.csv` |
| Session screens and exposure features | `24`, `25` | `selections/opera_session_screens.csv` |
| Text baselines and vision-language model scoring | `06`, `07`, `08`, `20`, `22`, `23`, `21` | `results/vlm_metrics_*`, `results/page_metrics_*`, `results/scale_summary_prehover.json`, `results/combo_lr_prehover.json` |
| Leak audit | `30` (OPeRA), `31`/`31b`/`32` (WebLINX), `33` (Mind2Web), `35` (AgentNet cursor rater 2) | `results/leak_probe_*`, `results/leak_agentnet_vlm_rater.*` |
| Model-level tests | `40`–`43` (synthetic cursor; WebLINX next click), `45`/`47` (target-patch swap), `48`/`49` (placebo comparison) | `results/e1*`, `results/e2_*`, `results/patch_swap.json`, `results/placebo_weblinx.json` |
| Robustness analyses | `46` (equivalence, permutation tests, difference-in-differences, common-box re-scoring) | `results/robustness_analyses.json` |
| Second model family | `51`, `52` (Gemma-3-12B-it) | `results/gemma_part2.json`, `results/page_metrics_gemma12b.json` |
| Figures | `50` | `paper/figures/` |

Shared code: `src/sightrec/` (`leakprobe.py` probe, `stats.py` cluster bootstrap, sign-flip permutation and
equivalence tests, `weblinx.py` WebLINX pairing, `task.py` prompt components and metrics, `screen.py` image utilities).

## Paper results and files

| Paper | File in `results/` |
|---|---|
| Leak audit table (OPeRA, WebLINX, AgentNet, Mind2Web) and Figure 3a | `leak_probe_opera.json`, `leak_probe_weblinx*.json`, `leak_probe_mind2web.json`, `leak_agentnet_vlm_rater.json`; rater 1 labels in `selections/agentnet_*_cursor_labels_rater1.csv` |
| Evaluation inflation table and Figure 3b–c | `e2_full_metrics.json`, `e1b_e2b_metrics.json`, `e2_ext_*_metrics.json`, `e2_500_*_metrics.json`, `robustness_analyses.json` |
| WebLINX confound checks | `robustness_analyses.json` (common box), `e2_diagnostic*.json` (locality), `patch_swap.json`, `placebo_weblinx.json` |
| Synthetic-cursor test | `e1_e2_pilot_metrics.json`, `e1b_e2b_metrics.json` |
| OPeRA screens versus text, model scale, equivalence | `vlm_metrics_*_prehover*.json`, `scale_summary_prehover.json`, `robustness_analyses.json` |
| OPeRA page-wide task and exposure history | `page_metrics_q*.json`, `traj_metrics_q8b.json` |
| Re-ranking combination | `combo_lr_prehover.json` |
| Second model family | `gemma_part2.json`, `page_metrics_gemma12b.json` |

## Citation

```bibtex
@article{yoon2026screenshot,
  author  = {Yoon, Yeo-Chan},
  title   = {The Screenshot Gives It Away: Auditing Action-Time Leakage in Human GUI Interaction Datasets},
  note    = {Manuscript under review},
  year    = {2026}
}
```

## Licence

Code: MIT (see `LICENSE`). Derived files in `results/` and `selections/` are released under the licence of the dataset
they derive from (OPeRA CC BY 4.0, WebLINX CC BY-NC-SA 4.0, AgentNet MIT).
