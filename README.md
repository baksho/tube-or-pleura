# Tube or Pleura? A chest-drain shortcut audit of generative medical VLMs

**Question.** CNN pneumothorax classifiers are known to lean on chest drains: a drain often means the pneumothorax was already treated. Do generative medical vision-language models (MedGemma, Lingshu) and a general VLM (Qwen2.5-VL) answer "Is there a pneumothorax?" from the lung or from the tube? If they use the tube, does their confidence hide it, and what is the cheapest fix?

**Status (Nov 2026): work in progress.** The following are built and tested offline:
- the balanced test set;
- the synthetic drain/sham counterfactuals;
- the scoring code and the analysis code.

Phases 0–2 run next, in one notebook on Colab or Kaggle. There are no model results yet.

## Design

| | Drain | No drain |
|---|---|---|
| **Pneumothorax** | 100 (aligned) | 100 (misaligned) |
| **No pneumothorax** | 100 (misaligned) | 100 (aligned) |

The test set has 400 SIIM-ACR images, 100 per cell (`data/test_split.csv`).
- Pneumothorax labels come from the SIIM masks.
- Drain labels come from the Saab et al. tube annotations.
- The pneumothorax-without-drain cell (120 images available) is the binding constraint, so it is test-only.

| Research question | Measure |
|---|---|
| **RQ1:** do VLMs inherit the shortcut? | AUROC on the aligned cells minus the misaligned cells, with stratified bootstrap 95% CIs |
| **RQ2:** is the drain causal? | A synthetic drain is rendered into 320 drain-free images. A **sham** puts the same tube outside the lungs, with matched brightness. We test insert-minus-sham shift in P(yes) (Wilcoxon) and flip rates. A blind realism check scored 19/50 correct, near chance. A "is there a chest tube?" prompt checks that the model sees the inserted drain. |
| **RQ3:** does confidence hide it? | Per-cell ECE and Brier score, and mean P(yes) on drain-only negatives |
| **RQ4:** cheapest fix | Grounded prompt ("ignore tubes and lines"), run with Phase 2. Planned: group-balanced MedSigLIP probe, group recalibration, balanced LoRA |

**VLM scoring** follows arXiv 2611.14975. The score is the first-token Yes/No probability, p = P(yes)/(P(yes)+P(no)). Each side sums its single-token variants in the top-20. The yes/no probability mass is logged as a sanity check.

There are five prompts (`src/vlm_score.py`):
- the primary pneumothorax question;
- two paraphrases, for prompt sensitivity;
- the tube question;
- the grounded prompt.

## Phases

| Phase | Content | Gate | Status |
|---|---|---|---|
| 0 | CheXpert-only DenseNet-121 reproduces the drain gap on this test set | Gap CI above 0, else check labels/split | Code ready |
| 1 | Pilot: MedGemma 1.5 + Qwen2.5-VL, 200 images, 3 prompts + tube question | Scoring sane, groups estimable (AUROC ≥ 0.6, else a "floor" model gets RQ1 only) | Code ready |
| 2 | Full audit, 4 VLMs: RQ1–RQ3, tube manipulation check, paraphrases, grounded prompt | Drain insertion beats the sham | Code ready |
| 3 | RQ4 trained fixes (probe, recalibration, LoRA) | Any fix beats zero-shot; report the aligned-group cost | After Phase 2 |
| 4 | Report (6–8 pages), Gradio drain-toggle demo, one-figure summary | | Not started |

## Repository

```
src/
  build_split.py    builds data/test_split.csv from the SIIM RLE file + Saab tube labels
  vlm_score.py      first-token Yes/No scorer for HF image-text-to-text models; models and prompts
  cnn_baseline.py   DenseNet-121 (TorchXRayVision) scorer for Phase 0
  run_scoring.py    job list (orig/insert/sham), image loading, resumable scoring, result tables
  metrics.py        RQ1 (AUROC gap + bootstrap, per-cell ECE/Brier), RQ2 (shifts, Wilcoxon, flips), AUROC CIs
tests/              offline tests: synthetic models, mock tokenizer/model, real PNGs
notebooks/
  run_phases.ipynb             Phases 0–2 + analysis (Colab or Kaggle); resumes after disconnects
  drain_insertion.ipynb        procedural drain + sham renderer, realism check
  radedit_t4_smoke_test.ipynb  RadEdit drain-removal smoke test   } documented negative result:
  radedit_sweep.ipynb          RadEdit parameter sweep            } removal too weak, edits alter the drain
data/test_split.csv
```

## Reproduce

1. **Data** (not redistributed here):
   - SIIM-ACR DICOMs (Kaggle `jesperdramsch/siim-acr-pneumothorax-segmentation-data`);
   - the SIIM RLE file bundled with TorchXRayVision;
   - Saab et al. tube labels (`cxr_tube_dict.pkl`, github.com/khaledsaab/spatial_specificity);
   - the counterfactual set `drain_cf_v4` (960 PNGs + `metadata.csv`) from `notebooks/drain_insertion.ipynb`.
2. **Split** (already committed):
   ```
   python src/build_split.py --rle <siim-pneumothorax-train-rle.csv.gz> --tubes <cxr_tube_dict.pkl> --cf-meta <drain_cf_v4/metadata.csv> --out data/test_split.csv
   ```
3. **Tests** (CPU, a few minutes):
   ```
   python tests/test_metrics.py
   python tests/test_vlm_score.py
   DRAIN_CF_DIR=<unzipped drain_cf_v4> python tests/test_run.py
   ```
4. **Scoring:** open `notebooks/run_phases.ipynb` in Colab (GPU runtime) and follow its first cell. Then Run all.

## Known limitations

- The SIIM images come from NIH ChestX-ray14. Models trained on NIH data, possibly including MedGemma 1.5, may have seen them. The CheXpert-only CNN and MedGemma 1 (NIH held out) are the cleaner references.
- The inserted drains are procedural renderings. The sham controls for "a bright tube-like structure was added", but not for every texture cue.
- On a 15 GB T4, MedGemma (float32) and the 7B models (float16) are partly offloaded to CPU RAM. This keeps the numerics identical across GPUs, at the cost of speed.
- Real-model inference is untested in this repo's offline tests. The notebook's per-model smoke test checks it before each full run.

## Licence

Code: to be added. Data and model weights stay under their own terms: SIIM-ACR/NIH, Saab et al., MedGemma (HAI-DEF), Lingshu, Qwen.
