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
- all derived metrics reported in the paper, with the per-decision and per-pair model outputs they are computed from
  (`results/`), and the lists of selected decisions, demonstrations, frames and cursor labels (`selections/`).

Raw data are **not** redistributed. Download them from the original releases (below).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.11
pip install -r requirements.txt
source env.sh                                           # sets PYTHONPATH=src and allocator/thread settings
```

Run every script from the repository root. GPU: the vision-language model runs use one GPU with at least 24 GB (2B to
12B models) or two 80 GB GPUs for the 32B model (`--max_memory 0:36GiB,1:36GiB`). Everything else, including the leak
audit and all evaluation scripts, runs on CPU.

## Data

Place the data under `data/raw/` (paths are relative to the repository root):

| Dataset | Source | Licence | Local path |
|---|---|---|---|
| OPeRA (filtered and full releases) | `NEU-HAI/OPeRA` on Hugging Face, revision `6f26a2c5cc69084f1714e39db9776e61791344d6` | CC BY 4.0 | `data/raw/opera/` |
| WebLINX | `McGill-NLP/WebLINX-full` on Hugging Face; the demonstrations in `selections/weblinx_demos_*.txt`, fetched with `scripts/31b_weblinx_download.py` | CC BY-NC-SA 4.0 | `data/raw/weblinx/` |
| AgentNet | `xlangai/AgentNet` on Hugging Face, revision `d76ee50a63fad81cfdbe576416757d7c2091ed50`; trajectories and the needed frames are fetched by `scripts/34_agentnet_sample_and_crop.py` | MIT | `data/raw/agentnet/` |
| Multimodal-Mind2Web | `osunlp/Multimodal-Mind2Web` on Hugging Face, files `test_task-00000` and `test_website-00000` | see dataset card | `data/raw/mind2web_mm/` |

Model revisions (Hugging Face commit hashes) are pinned in `src/sightrec/models.py` and used by every script that
loads a model: Qwen3-VL-2B/4B/8B/32B-Instruct, Qwen2.5-VL-7B-Instruct, OpenCUA-7B and Gemma-3-12B-it.

## Naming keys

**Condition codes** used in scripts and result files, and their names in the paper:

| Code | Paper name | Task |
|---|---|---|
| `B0_dom_rank` | DOM rank (Amazon's ranking; non-model baseline) | visible-candidate |
| `B1` | *Text* | visible-candidate |
| `B1_ocr` | *Text + OCR* | visible-candidate |
| `B3_raw` | *Text + screenshot* | visible-candidate |
| `B3_neutral` | *Text* + screenshot with hover styling neutralized (click-time screens only; Section 3.3) | visible-candidate |
| `P0` / `P0_dom_rank` | DOM rank | page-wide |
| `P1` | *Page text* | page-wide |
| `P1_vis` | *Visibility* | page-wide |
| `P3_raw` | *Visibility + screenshot* | page-wide |
| `T1_ocr` | *Visibility + history* | page-wide, exposure history |
| `T3_traj` | *Visibility + history + screenshots* | page-wide, exposure history |

Other codes: `LEAK_hover_raw` is the hover-colour detector, `LEAK_learned_probe_neut` the learned probe on neutralized
screens (`06_baselines.py`); `dev_pilot` / `holdout_users` are the development and held-out user splits; `q2b`, `q4b`,
`q8b`, `q32b` the Qwen3-VL sizes (files without a size tag are 2B).

**File prefixes and keys in `results/`:**

| Prefix | Meaning |
|---|---|
| `*_prehover*` | OPeRA **pre-action** screens (the earlier screenshot of the same page); files without it use click-time screens |
| `e1_pilot_*` | synthetic-cursor test, step-level instructions (pre-registered 60-step pilot) |
| `e1b_*` | synthetic-cursor test, task-level instructions |
| `e2_pilot_*`, `e2_full_*` | WebLINX next-click test, Qwen3-VL-8B: pilot of 100 pairs / initial sample (120 demonstrations, 633 pairs) |
| `e2b_full_*` | WebLINX next-click test, Qwen2.5-VL-7B, initial sample |
| `e2_ext_*` | next-click test, replication sample (380 demonstrations, 1,995 pairs) |
| `e2_500_*` | next-click test, all 500 demonstrations (2,628 pairs) |
| `e2_diagnostic*` | locality check of the next-click test (screens nearly identical outside the target) |
| `e2_patchswap_*`, `e2_placebo_*` | model outputs of the target-patch swap and of the placebo comparison |
| `leak_probe_*`, `leak_agentnet_*` | leak audit |
| `vlm_scores_*`, `vlm_per_sample_*`, `vlm_metrics_*` | OPeRA visible-candidate task: model scores, per-decision metrics, summary |
| `page_metrics_*`, `traj_metrics_*` | OPeRA page-wide task and exposure history (per-decision metrics in `*_per_sample.csv`) |
| `baseline_*` | OPeRA non-model baselines and leakage detectors (`06_baselines.py`) |

Inside the JSON files of `42_eval_cursor_and_next_click.py`, keys `E1_<model>`, `E1_primary_opencua_minus_qwen` and
`E1_go` hold the synthetic-cursor test and key `E2` the next-click test.

## Pipeline

| Step | Scripts | Output |
|---|---|---|
| OPeRA decisions, candidates and user split | `01`–`05`, `09` | `data/processed/opera_choice_valid.jsonl`, `opera_exclusions*.csv`, `opera_split.csv` (released as `selections/opera_user_split.csv`) |
| Pre-action screens and their visibility | `11`, `04` (OCR), `12` | `data/processed/opera_prehover_selection.csv`, `opera_choice_prehover_valid.jsonl`, `opera_preaction_screens.csv` (released as `selections/opera_preaction_screens.csv`) |
| Session screens and exposure features | `24`, `04` (OCR), `25` | `data/processed/opera_traj_selection.csv` (released as `selections/opera_session_screens.csv`), `opera_traj_exposure.jsonl`, `results/traj_exposure_validation.json` |
| Text baselines and vision-language model scoring | `06`, `07`, `08`, `20`, `22`, `23`, `21` | `results/baseline_*`, `vlm_*`, `page_metrics_*`, `traj_metrics_q8b*`, `scale_summary_prehover.json`, `combo_lr_prehover.json` |
| Leak audit | `30` (OPeRA), `31`/`31b`/`32` (WebLINX), `33` (Mind2Web), `34` (AgentNet steps, frames, crops), `35` (AgentNet cursor rater 2) | `results/leak_probe_*`, `results/leak_agentnet_vlm_rater.*` |
| Model-level tests | `40`–`43` (synthetic cursor; WebLINX next click), `45`/`47` (target-patch swap), `48`/`49` (placebo comparison) | `results/e1*`, `results/e2*`, `results/patch_swap.json`, `results/placebo_weblinx.json` |
| Robustness analyses | `46` (equivalence, permutation tests, difference-in-differences, common-box re-scoring) | `results/robustness_analyses.json`, `results/r4_same_position_pairs.csv` |
| Second model family | `51`, `22`, `52` (Gemma-3-12B-it) | `results/gemma_part2.json`, `results/page_metrics_gemma12b*` |
| Additional tables and numbers | `53` (Table 9), `54` (Table 10 held-out intervals), `55` (OPeRA descriptives), `56` (synthetic-cursor counts) | `results/page_breakdown_q8b.json`, `traj_coprimary_q8b.json`, `opera_descriptives.json`, `synthetic_cursor_shift.json` |
| Figures | `50` | `figures/`, `results/fig3_values.json` |

The files in `selections/` are copies of pipeline outputs under `data/processed/` and `data/raw/` (they let you skip
the selection steps): `opera_user_split.csv` = `opera_split.csv` (05); `opera_preaction_screens.csv` =
`opera_preaction_screens.csv` (12: `opera_prehover_selection.csv` of 11 plus the flag `visible_candidate_task`, True for
the 137 decisions of the visible-candidate task, which are also the 137 pairs of the OPeRA leak audit);
`opera_session_screens.csv` = `opera_traj_selection.csv` (24); `weblinx_demos_*.txt` (31); `agentnet_*_steps.json` =
`data/raw/agentnet/sample_click_steps[_winmac].json` (34); `agentnet_*_cursor_labels_rater1.csv` = the unblinded labels
of rater 1 (34 `unblind`).

Shared code: `src/sightrec/` (`leakprobe.py` probe, `stats.py` cluster bootstrap, sign-flip permutation and
equivalence tests, `weblinx.py` WebLINX pairing, `task.py` prompt components, metrics and `user_bootstrap`,
`screen.py` image utilities and hover neutralization, `models.py` pinned model revisions).

## AgentNet cursor check: steps, frames and crops

`scripts/34_agentnet_sample_and_crop.py` recreates the inputs of `35_agentnet_cursor_rater.py` and
`40_synthetic_cursor_test.py`. It reads the central directory of AgentNet's split image archives and then each needed
frame with HTTP range requests, so only about 40 MB (Windows/macOS) and a few hundred MB (Ubuntu) are transferred.

```bash
for OS in ubuntu winmac; do
  python scripts/34_agentnet_sample_and_crop.py download --os $OS   # trajectory files
  python scripts/34_agentnet_sample_and_crop.py index    --os $OS   # ZIP central directory
  python scripts/34_agentnet_sample_and_crop.py sample   --os $OS   # click steps, seed 20261108 (= selections/agentnet_*_steps.json)
  python scripts/34_agentnet_sample_and_crop.py fetch    --os $OS   # action and previous-step frames
  python scripts/34_agentnet_sample_and_crop.py crops    --os $OS   # 240x240 crops, hidden key, contact sheets
done
```

Ubuntu: 60 random tasks, up to two random single left-click steps each (119 steps, 105 with a previous-step frame).
Windows/macOS: one random click step per task until 60 steps (56 with a previous-step frame). Crops were saved under
random names for blinding; `crops` reuses the released names (`crop_id` in `selections/agentnet_*_cursor_labels_rater1.csv`),
so the recreated crops, key file and sheet order are identical to those labelled (`--fresh_ids` draws new names).

Rater 1 labelled the shuffled contact sheets and its label file was hashed before the key was opened. The blind label
files and their SHA-256 hashes are in `selections/` (`sha256sum -c selections/agentnet_cursor_labels_rater1_blind.sha256`):

| File | SHA-256 |
|---|---|
| `agentnet_ubuntu_cursor_labels_rater1_blind.csv` | `16144b086dcba6dfe991a8047606a2746a2414c00cfe4a5bbd9458ab9c940331` |
| `agentnet_winmac_cursor_labels_rater1_blind_pos.csv` (labels by sheet and position) | `a01b01e158c35799026e811c69bae407b463d0b7e1a0e7e78812209e88c39479` |
| `agentnet_winmac_cursor_labels_rater1_blind.csv` (same, with crop names from the sheet order) | `0371e3a6b4e5d862f926717d2a871c66313b7fae96e6a94f4f34b3bff37f067e` |

In the Ubuntu file, 7 crop names were mistyped when read off the sheets; `agentnet_ubuntu_cursor_labels_rater1_blind_idfixed.csv`
corrects the names to those in the key and leaves every label unchanged. `34 ... unblind` joins a blind label file
(`labels_blind.csv` in the crop directory) with the key.

## Reproducing each results file

Commands are run from the repository root after `source env.sh`. GPU steps are marked; all other commands run on CPU
and, unless noted, need only the files already in `results/` and `selections/`. Bootstrap replicate counts:
`sightrec.task.user_bootstrap` uses 2,000 replicates (seed 0); `sightrec.stats.summarize` uses 4,000 replicates for
its 95% and 90% intervals and 10,000 sign flips for the permutation p-value.

**OPeRA preparation** (needs raw OPeRA; writes `data/processed/`):

```bash
python scripts/01_opera_index.py && python scripts/02_extract_images.py && python scripts/03_build_samples.py
python scripts/04_screen_features.py && python scripts/05_make_split.py && python scripts/09_alignment_checks.py
python scripts/11_preaction_samples.py --select --extract
OCR_CACHE=ocr_cache_prehover python scripts/04_screen_features.py --samples opera_prehover_input.jsonl --out opera_prehover_screen_features.jsonl
python scripts/12_preaction_valid.py
python scripts/24_session_screens.py --select --extract
OCR_CACHE=ocr_cache_traj python scripts/04_screen_features.py --samples opera_traj_screens_input.jsonl --out opera_traj_screen_features.jsonl
python scripts/25_exposure_features.py                       # -> results/traj_exposure_validation.json
```

**OPeRA results:**

| Results file(s) | Command(s) |
|---|---|
| `baseline_{metrics,ranks,features}_{SPLIT}.*` (click-time) | `python scripts/06_baselines.py --split SPLIT` for SPLIT in `dev_pilot`, `holdout_users` |
| `baseline_{metrics,ranks,features}_{SPLIT}_prehover.*` | `python scripts/06_baselines.py --split SPLIT --samples opera_choice_prehover_valid.jsonl --tag _prehover` |
| `vlm_scores_{SPLIT}.jsonl` (GPU) | `python scripts/07_vlm_rank.py --split SPLIT --out vlm_scores_SPLIT.jsonl`; 4B/8B: add `--model Qwen/Qwen3-VL-4B-Instruct --out vlm_scores_SPLIT_q4b.jsonl` (8B: `_q8b`) |
| `vlm_scores_{SPLIT}_prehover[_q4b,_q8b,_q32b].jsonl` (GPU) | `python scripts/07_vlm_rank.py --split SPLIT --samples opera_choice_prehover_valid.jsonl --conditions B1,B1_ocr,B3_neutral,B3_raw --out vlm_scores_SPLIT_prehover.jsonl` (2B); other sizes add `--model Qwen/Qwen3-VL-{4B,8B,32B}-Instruct` and the size tag in `--out`; 32B also `--max_memory 0:36GiB,1:36GiB` |
| `vlm_metrics_{SPLIT}[_q4b,_q8b].json`, `vlm_per_sample_*` (click-time: holdout +0.150 [+0.103, +0.189]; 4B/8B gains) | `python scripts/08_eval_vlm.py --scores vlm_scores_SPLIT[TAG].jsonl --split SPLIT --tag "[TAG]" --base_tag ""` |
| `vlm_metrics_{SPLIT}_prehover[TAG].json`, `vlm_per_sample_*` | `python scripts/08_eval_vlm.py --scores vlm_scores_SPLIT_prehover[TAG].jsonl --split SPLIT --tag _prehover[TAG] --base_tag _prehover --pairs B3_raw-B1,B3_raw-B1_ocr,B1_ocr-B1,B3_neutral-B1` |
| `scale_summary_prehover.json` | `python scripts/23_scale_summary.py` |
| `combo_lr_prehover.json` | `python scripts/21_rerank_combination.py` (defaults: `--models q2b,q4b,q8b,q32b --seeds 10`) |
| `page_metrics_q{4b,8b,32b}.json` + `_per_sample.csv` | GPU: `python scripts/20_page_rank.py --model Qwen/Qwen3-VL-8B-Instruct --splits dev_pilot,holdout_users --out page_scores_q8b.jsonl` (32B: add `--max_memory ...`); then `python scripts/22_eval_page.py --scores page_scores_q8b.jsonl --out page_metrics_q8b.json` |
| `page_metrics_q2b.json` + `_per_sample.csv` | GPU: `20_page_rank.py --splits dev_pilot --out page_scores_dev_pilot_q2b.jsonl` and `--splits holdout_users --out page_scores_holdout_users_q2b.jsonl`; then `22_eval_page.py --scores page_scores_dev_pilot_q2b.jsonl page_scores_holdout_users_q2b.jsonl --out page_metrics_q2b.json` |
| `traj_metrics_q8b.json` + `_per_sample.csv` | GPU: `20_page_rank.py --model Qwen/Qwen3-VL-8B-Instruct --splits SPLIT --conditions T1_ocr,T3_traj --out traj_scores_SPLIT_q8b.jsonl` for both splits; then `22_eval_page.py --scores page_scores_q8b.jsonl traj_scores_dev_pilot_q8b.jsonl traj_scores_holdout_users_q8b.jsonl --out traj_metrics_q8b.json --pairs T1_ocr-P1_vis,T3_traj-T1_ocr,T3_traj-P3_raw,T1_ocr-P1,T3_traj-P1_vis,T1_ocr-P0_dom_rank,T3_traj-P0_dom_rank,P3_raw-P1_vis` |
| `page_breakdown_q8b.json` (Table 9) | `python scripts/53_page_breakdown.py` |
| `traj_coprimary_q8b.json` (Table 10, held-out 97.5% intervals) | `python scripts/54_exposure_coprimary.py` |
| `opera_descriptives.json` (exclusion counts, gaps, DOM ranks, OCR box heights, exposure shares) | `python scripts/55_opera_descriptives.py` (needs `data/processed/`) |
| `leak_probe_opera.json`, `leak_probe_opera_per_screen.csv` | `python scripts/30_leak_opera.py` (needs `data/processed/` and screenshots) |
| `vlm_scores_prehover_gemma12b.jsonl` (GPU) | `python scripts/51_gemma_opera.py --task visible --out vlm_scores_prehover_gemma12b.jsonl` |
| `page_metrics_gemma12b.json` + `_per_sample.csv` | GPU: `python scripts/51_gemma_opera.py --task page --shard K --nshards 3 --out page_scores_gemma12b_sK.jsonl` (K = 0, 1, 2); then `22_eval_page.py --scores page_scores_gemma12b_s0.jsonl page_scores_gemma12b_s1.jsonl page_scores_gemma12b_s2.jsonl --out page_metrics_gemma12b.json` |
| `gemma_part2.json` | `python scripts/52_gemma_eval.py` |

The page-wide raw score files (`page_scores_*.jsonl`, `traj_scores_*.jsonl`; 2.5 to 7.6 MB each) are not included;
their per-decision metrics (`*_per_sample.csv`) are.

**WebLINX, AgentNet and Mind2Web results:**

| Results file(s) | Command(s) |
|---|---|
| `selections/weblinx_demos_*.txt` | `python scripts/31_weblinx_sample_ids.py` (seeds 20261108 and 20261109), then `python scripts/31b_weblinx_download.py selections/weblinx_demos_all500.txt` |
| `leak_probe_weblinx.json` / `_ext.json` / `_500.json` | `python scripts/32_leak_weblinx.py --demos selections/weblinx_demos_initial120.txt --out leak_probe_weblinx.json`; `--demos selections/weblinx_demos_replication380.txt --out leak_probe_weblinx_ext.json`; `--demos selections/weblinx_demos_all500.txt --out leak_probe_weblinx_500.json` |
| `leak_probe_mind2web.json` | `python scripts/33_leak_mind2web.py` |
| `leak_agentnet_vlm_rater.{csv,json}` (GPU) | `python scripts/35_agentnet_cursor_rater.py` (crops from `34 ... crops`) |
| `e2_pilot_qwen3vl8b.jsonl` (GPU) | `python scripts/41_weblinx_next_click.py --demos selections/weblinx_demos_initial120.txt --n 100 --out e2_pilot_qwen3vl8b.jsonl` |
| `e2_full_qwen3vl8b.jsonl`, `e2b_full_qwen25vl7b.jsonl` (GPU) | `41_weblinx_next_click.py --demos selections/weblinx_demos_initial120.txt --n 0 --out e2_full_qwen3vl8b.jsonl`; same with `--model qwen25vl7b --out e2b_full_qwen25vl7b.jsonl` |
| `e2_ext_{MODEL}.jsonl`, `e2_500_{MODEL}.jsonl` (GPU) | `41_weblinx_next_click.py --model MODEL --demos selections/weblinx_demos_replication380.txt --n 0 --out e2_ext_MODEL.jsonl`; `--demos selections/weblinx_demos_all500.txt --n 0 --out e2_500_MODEL.jsonl` (MODEL = `qwen3vl8b`, `qwen25vl7b`) |
| `e1_pilot_{MODEL}.jsonl`, `e1b_{MODEL}.jsonl` (GPU) | `python scripts/40_synthetic_cursor_test.py --model MODEL --n 60 --instr step --out e1_pilot_MODEL.jsonl`; `--instr task --out e1b_MODEL.jsonl` (MODEL = `opencua7b`, `qwen25vl7b`) |
| `e1_e2_pilot_metrics.json` | `python scripts/42_eval_cursor_and_next_click.py --e1 e1_pilot_opencua7b.jsonl e1_pilot_qwen25vl7b.jsonl --e2 e2_pilot_qwen3vl8b.jsonl --out e1_e2_pilot_metrics.json` |
| `e1b_e2b_metrics.json` | `42_eval_cursor_and_next_click.py --e1 e1b_opencua7b.jsonl e1b_qwen25vl7b.jsonl --e2 e2b_full_qwen25vl7b.jsonl --out e1b_e2b_metrics.json` |
| `e2_full_metrics.json`, `e2_ext_*_metrics.json`, `e2_500_*_metrics.json` | `42_eval_cursor_and_next_click.py --e2 e2_full_qwen3vl8b.jsonl --out e2_full_metrics.json` (likewise `--e2 e2_ext_MODEL.jsonl --out e2_ext_MODEL_metrics.json`, `--e2 e2_500_MODEL.jsonl --out e2_500_MODEL_metrics.json`) |
| `synthetic_cursor_shift.json` (e.g. 57 of 60 OpenCUA predictions unchanged within 5 px) | `python scripts/56_cursor_prediction_shift.py` |
| `e2_diagnostic.json` / `e2_diagnostic_500.json` | `python scripts/43_weblinx_locality_check.py` (initial sample) / `--demos selections/weblinx_demos_all500.txt --scores e2_500_qwen3vl8b.jsonl --out e2_diagnostic_500.json` |
| `e2_patchswap_qwen3vl8b_s*.jsonl` (GPU) | `python scripts/45_weblinx_patch_swap.py --shard K --nshards N --out e2_patchswap_qwen3vl8b_sK.jsonl` (any sharding; the released run used shards 1 and 2 of 3, and shard 0 of 3 split into shards 0 and 3 of 6, files `s0a`, `s0b`) |
| `patch_swap.json` | `python scripts/47_patch_swap_eval.py` |
| `e2_placebo_qwen3vl8b_s*.jsonl` (GPU) | `python scripts/48_weblinx_placebo.py --shard K --nshards 2 --out e2_placebo_qwen3vl8b_sK.jsonl` (K = 0, 1) |
| `placebo_weblinx.json` | `python scripts/49_placebo_eval.py` |
| `robustness_analyses.json`, `r4_same_position_pairs.csv` | `python scripts/46_robustness_analyses.py` |
| `fig3_values.json`, `figures/` | `python scripts/50_figures.py` (Figure 1 needs `data/processed/` and the AgentNet crops; `python scripts/50_figures.py fig2 fig3` needs only `results/`) |

## Paper results and files

| Paper | File in `results/` |
|---|---|
| Section 3.3 neutralization probe (Hit@1 0.40 vs chance 0.15, development set, click-time) | `baseline_metrics_dev_pilot.json` (`LEAK_learned_probe_neut`; neutralization: `sightrec.screen.neutralize_hover`) |
| Section 3.4 OCR box heights (0.063 vs 0.038 at the click, 0.055 vs 0.039 before it) | `postreview_geometry_control.json` |
| Leak audit table (OPeRA, WebLINX, AgentNet, Mind2Web) and Figure 3a | `leak_probe_opera.json`, `leak_probe_weblinx*.json`, `leak_probe_mind2web.json`, `leak_agentnet_vlm_rater.json`; rater 1 labels in `selections/agentnet_*_cursor_labels_rater1.csv` |
| Evaluation inflation table and Figure 3b–c | `e2_full_metrics.json`, `e1b_e2b_metrics.json`, `e2_ext_*_metrics.json`, `e2_500_*_metrics.json`, `robustness_analyses.json` (`opera_reversal_did`), `fig3_values.json` |
| OPeRA click-time gains (Section 6.2) | `vlm_metrics_holdout_users.json`, `vlm_metrics_dev_pilot.json`, `vlm_metrics_*_q4b.json`, `vlm_metrics_*_q8b.json` |
| WebLINX confound checks | `robustness_analyses.json` (`weblinx_common_box`), `e2_diagnostic_500.json` (`same_position_and_outside<=median`), `patch_swap.json`, `placebo_weblinx.json` |
| Synthetic-cursor test | `e1_e2_pilot_metrics.json`, `e1b_e2b_metrics.json`, `synthetic_cursor_shift.json` |
| OPeRA decisions and exclusions (Sections 5.1, 7.1) | `opera_descriptives.json` |
| Hover-colour detector on click-time and pre-action screens (Section 7.1) | `baseline_metrics_{dev_pilot,holdout_users}[_prehover].json` (`LEAK_hover_raw`) |
| OPeRA screens versus text, model scale, equivalence | `vlm_metrics_*_prehover*.json`, `scale_summary_prehover.json`, `robustness_analyses.json` (`part2_equivalence`) |
| OPeRA page-wide task (Tables 8, 9) | `page_metrics_q*.json`, `page_breakdown_q8b.json` |
| Exposure history (Table 10) | `traj_coprimary_q8b.json` (held-out, 97.5%), `traj_metrics_q8b.json` (all 316, 95%), `opera_descriptives.json` (`exposure`) |
| Re-ranking combination | `combo_lr_prehover.json` |
| Second model family | `gemma_part2.json`, `page_metrics_gemma12b.json` |

## Additional robustness analyses

These analyses address questions about the audit and were run after the main results. All run on CPU from the released
per-sample outputs (`PYTHONPATH=src python scripts/<script>`; scripts 71 to 77 also need `SIGHTREC_PRED_DIR=results`).

| Question (paper section) | Script | Output in `results/` |
|---|---|---|
| OPeRA geometry control, box heights, common candidates, fixed-size regions (3.4, 6.1) | `60_geometry_control.py` | `postreview_geometry_control.json` |
| Hover on pre-action screens and re-analysis without them (7.1) | `61_preaction_hover.py` | `postreview_preaction_hover.json` |
| Equivalence at several margins, minimum detectable effects (5.5, 7.3) | `62_equivalence_margins.py` | `postreview_equivalence_margins.json` |
| Probe over fold seeds, within-pair permutation, chance levels, neutralized screens (3.3, 6.1) | `63_probe_inference.py` | `postreview_probe_inference.json` |
| Position-based and viewport-aware click models (7.3) | `64_click_models.py` | `postreview_click_models.json` |
| WebLINX shared helpers | `70_review_common.py` | |
| Patch swap and placebo on one common pair set (6.2) | `71_same_subset_decomposition.py` | `71_same_subset_decomposition.json` |
| Control-screen quality and events between screens (6.2) | `72_control_quality_intervening.py` | `72_control_quality_intervening.json` |
| Time between screens and recency (6.2) | `73_time_gaps_recency.py` | `73_time_gaps_recency.json` |
| Screenshots captured after the click (6.2) | `74_postclick_frame_check.py` | `74_postclick_frame_check.json` |
| Cursor in WebLINX screenshots (Table 1) | `75_cursor_presence.py` | `75_cursor_presence_auto.json` |
| WebLINX probe variants and pair counts (6.1) | `76_probe_variant_counts.py` | `76_probe_variant_counts.json` |
| Holm correction over the paired tests of Tables 4 and 5 (6.1, 6.2) | `77a_weblinx_probe_per_screen.py`, `77_holm_part1.py` | `77a_weblinx_probe_per_pair.json`, `77_holm_part1.json` |

## Extensions and additional datasets

Each of these analyses was registered before its results (paper, Section 5.8).

| Analysis (paper section) | Scripts | Outputs in `results/` |
|---|---|---|
| AdSERP audit on Google result pages: probe, cursor, descriptives (5.2, 6.1) | `95_adserp_common.py`, `95_adserp_ocr.py`, `95_adserp_frames.py`, `95_adserp_probe.py`, `95_adserp_cursor.py`, `95_adserp_descriptives.py` | `adserp_probe.json`, `adserp_probe_per_pair.csv`, `adserp_cursor.json`, `adserp_cursor_per_pair.csv`, `adserp_descriptives.json`; masking checks `95_adserp_masking_checks.py` → `adserp_masking_checks.json` |
| AgentNet extension, 200 Windows and macOS steps (5.4, 6.1) | `34b_agentnet_extension_sample_and_crop.py`, `35b_agentnet_extension_rater2.py`, `36_agentnet_extension_eval.py` | `leak_agentnet_extension.json`; steps in `selections/agentnet_winmac_steps_ext.json` |
| WebLINX second extension, 500 demonstrations (5.3, 6.2) | `78a_weblinx_extension2_ids.py`, `78b_weblinx_extension2_infer.py`, `78c_weblinx_extension2_eval.py` | `weblinx_extension2_eval.json`, `e2_ext2_*.jsonl`; demos in `selections/weblinx_demos_extension2_500.txt` |
| CUA-Suite frame-selection rules (5.5, 6.3) | `90_cuasuite_index.py`, `90_cuasuite_frames.py`, `90_cuasuite_rater2.py`, `90_cuasuite_eval.py`, `90_cuasuite_exploratory.py`, `91_cuasuite_rater1_eval.py` | `cuasuite_frame_rules.json`, `cuasuite_rater2_scores.json`, `cuasuite_rater1.json`, `cuasuite_exploratory.json` |
| Fine-tuning on action-time versus earlier screens (6.4) | `80_build_train_pairs.py`, `81_finetune_lora.py`, `82_eval_finetuned.py`, `83_training_harm_analysis.py`; added seeds and placebo `84_training_harm_seeds.py` | `training_harm_analysis.json`, `training_harm_train_summary.json`, `training_harm_seeds.json`, `training_harm_*preds*.jsonl`; training demos in `selections/weblinx_demos_train_rest.txt` |
| Placebo comparison for Qwen2.5-VL-7B (6.2) | `85_placebo_qwen25vl7b.py` | `placebo_qwen25vl7b.json`, `placebo_qwen25vl7b_per_pair.jsonl` |
| Rebuilt See, Think, Act setting on OPeRA (6.5) | `96_sta_common.py`, `96_sta_build.py`, `96_sta_train.py`, `96_sta_eval.py`, `96_sta_analysis.py` | `sta_analysis.json`, `sta_data_summary.json`, `sta_preds_*.jsonl`; recency checks `97_sta_recency_checks.py` → `sta_recency_checks.json` |
| AdSERP click-prediction case study (7.4) | `98_adserp_case_build.py`, `98_adserp_case_rank.py`, `98_adserp_case_eval.py` | `adserp_case_{8b,4b,2b}.json`, `adserp_case_per_trial_*.csv`, `adserp_case_scores_*.jsonl` |
| Additional analyses: WebLINX placebo on all pairs, OPeRA DiD by model size (6.2) | `99_placebo_bookkeeping.py`, `99_opera_did_by_size.py` | `additional_placebo_bookkeeping.json`, `additional_opera_did_by_size.json` |
| AdSERP placebo and masking (6.2, 7.4) | `99_adserp_placebo_build.py`, `99_adserp_placebo_rank.py`, `99_adserp_placebo_eval.py` | `additional_adserp_placebo.json`, `additional_adserp_placebo_per_trial.csv` |
| CUA-Suite rater 1 on all frame rules (6.3) | `90_cuasuite_blind2.py`, `91b_cuasuite_rater1_all_rules_eval.py` | `additional_cuasuite_rater1_all_rules.json` |

Data for AdSERP (Zenodo record 15236546, CC BY 4.0) and CUA-Suite (Hugging Face `ServiceNow/VideoCUA`, MIT) go under
`data/raw/adserp/` and `data/raw/cuasuite/`; the scripts download only the files they need.

## Citation

```bibtex
@article{yoon2026screenshot,
  author  = {Yoon, Yeo-Chan},
  title   = {The Screenshot Gives It Away: Action-Time Leakage in Screen-Grounded User Behavior Data},
  note    = {Manuscript under review},
  year    = {2026}
}
```

## Licence

Code: MIT (see `LICENSE`). Derived files in `results/` and `selections/` are released under the licence of the dataset
they derive from (OPeRA CC BY 4.0, WebLINX CC BY-NC-SA 4.0, AgentNet MIT).
