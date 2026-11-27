# Uncertainty as an Underconstrained Axis in Lossy Compression

[![Paper](https://img.shields.io/badge/NeurIPS%202026-paper-68448B)](https://neurips.cc/virtual/2026/loc/paris/poster/156038)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-1.13%2B-EE4C2C?logo=pytorch&logoColor=white)
[![Checkpoints](https://img.shields.io/badge/checkpoints-download-555)](https://partage.imt.fr/index.php/s/C6twZ7Kn68GM7Lj)

Enzo Tartaglione (LTCI, Télécom Paris, Institut Polytechnique de Paris; CNR-ISASI, Italy)

Code and result files for the [NeurIPS 2026 paper](https://neurips.cc/virtual/2026/loc/paris/poster/156038).

<p align="center">
  <img src="assets/teaser.png" width="85%" alt="Original image, vanilla Ballé2018 and saliency-weighted fine-tune reconstructions, with their DeepLabV3 segmentations: mIoU 0.63 and 0.96">
</p>

Vanilla Ballé2018 at q = 4 (centre) and a saliency-weighted fine-tune of the same codec (right). Both decode deterministically (`U = 0`) and look alike, but they place the distortion differently, and DeepLabV3 goes from mIoU 0.63 (0.41 bpp) to 0.96 (0.51 bpp).

Rate-distortion theory constrains the expected distortion at a given rate, but not the predictive uncertainty `U`, the conditional variance of the reconstruction given the source. The paper studies `U` as a third axis of lossy compression:

- For the Gaussian source, a closed-form uncertainty-rate-distortion (URD) surface with an optimum at `U* > 0`, and converses for additive-noise channels and K-level quantisers.
- At matched rate and matched injected decoder-noise variance, moving a quarter of the noise from the background to the objects costs up to 25 mIoU points in segmentation, while the pixel-space `U` stays within 11%. A region-weighted functional, `Phi_fg`, predicts this cost across two segmentation models, three rates, two codecs, SAM2, captioning and speech recognition; it is weak or absent for zero-shot CLIP and monocular depth.
- Sampling temperature moves Whisper and Qwen2.5 along the same axis.

## Quick start

```bash
git clone https://github.com/enzotarta/uncertainty-rate-distortion
cd uncertainty-rate-distortion
pip install -r requirements-analysis.txt
python analysis/verify_claims.py      # recompute the numbers stated in the paper (CPU, about a minute)
jupyter lab notebooks/
```

## Notebooks

One notebook per contribution. They read only the released result files, run on a CPU and are saved with their outputs, so they can be read directly on GitHub. They also hold the protocols and results that the paper leaves to the code release.

| Notebook | Content | Paper |
|---|---|---|
| [`01_urd_surface`](notebooks/01_urd_surface.ipynb) | `U` is not fixed by rate and distortion; the Gaussian URD surface and its optimum `U*`; the relation to R-D-P; practical codecs do best at `U = 0` | Sec. 3.1-3.2 and 4, Fig. 2, Apps. A, C |
| [`02_converses`](notebooks/02_converses.ipynb) | converses for linear-mean and K-level channels, their lower envelope and what goes below it, the right-arm bound for every channel, non-Gaussian sources | Sec. 3.3-3.4, App. A |
| [`03_spatial_allocation`](notebooks/03_spatial_allocation.ipynb) | decoder noise costs segmentation accuracy; at a fixed amount of noise, the cost depends on where the noise is placed, and `Phi_fg` predicts it; continuous allocation; other codecs, masks, tasks and speech; the variance head; the Phi-aware codec | Sec. 3.5, 4.1-4.3, Figs. 3-4, App. B |
| [`04_off_the_shelf`](notebooks/04_off_the_shelf.ipynb) | sampling temperature moves Whisper and Qwen2.5 along the URD axis; MSE and LPIPS have different optima in a diffusion codec | Sec. 4.3, Fig. 6 |

The notebooks write Figs. 2, 3, 4 and 6 of the paper to `figures/`. Three rows of notebook 03 need the per-pixel `U` maps: run `bash scripts/fetch_assets.sh umaps` first.

## Checking the numbers

`analysis/verify_claims.py` recomputes the numbers stated in the paper and in the notebooks from the per-sample result files in `data/downstream_results/`, and prints each one next to where it is stated:

```
[PASS   ] 4.2-h  continuous allocation: monotone 9/9; up to r=0.5, U 0.89-1.04x and D 0.89-1.01x of bg-only; drop up to 25 pts
           stated in: Abstract, Sec. 4.2, nb03 sec. 3 | recomputed: monotone 9/9, U ratio [0.89, 1.04], D ratio [0.89, 1.01], max drop 0.252
```

Two claims are `PENDING` because their result files are not in this release (SAM2 and NYU depth, 4.2-q and 4.2-t), and the claims that need the per-pixel `U` maps are `MISSING` until `bash scripts/fetch_assets.sh umaps` has been run. `python theory/check_theory_claims.py` checks the Gaussian-source results numerically.

The Whisper entropies in Sec. 4.3 (claim 4.3-c) were logged with the sampling temperature applied twice. The released sweep also has the corrected column, `U_audio_fixed`, checked by claim 4.3-c2; the conclusion is the same (median within-group r +0.82 instead of +0.85). [CHANGES.md](CHANGES.md) lists this and the corrections made since the submitted version.

## Layout

```
notebooks/                  one notebook per contribution, saved with their outputs
analysis/urd_analysis.py    loading of the result files, statistics and tables used by the notebooks
analysis/verify_claims.py   recomputes the stated numbers from data/downstream_results
theory/                     Gaussian-source results: urd_theory.py, urd_demo.py, check_theory_claims.py
experiments/                the scripts that produced the results, one per experiment
demo_diffusion/             URD axis on a small pretrained DDPM (init-noise sweep), about 2.5 min on one GPU
data/downstream_results/    per-sample result files (.csv.gz) and the CDC, Kodak and pixel-noise results
scripts/fetch_assets.sh     downloads and checks the release assets (checkpoints, per-pixel U maps)
figures/                    written by the notebooks and the figure scripts in experiments/
```

## Reproducing the experiments

Environments:

- `requirements.txt`: the codec experiments (Python 3.10, `torch==1.13.1`, `torchvision==0.14.1`, `compressai==1.2.4`). Training and evaluation fit on one 24 GB GPU.
- `requirements-foundation.txt`: the foundation-model experiments (Whisper, Qwen2.5, BLIP, CLIP, SAM2, Depth Anything V2, Encodec).
- `requirements-saliency.txt`: the U2-Net saliency maps from `rembg`, which needs numpy 2 and so goes in a separate environment.
- `requirements-analysis.txt`: the notebooks and `verify_claims.py`. The saved outputs come from Python 3.14 with numpy 2.5, scipy 1.18, pandas 3.1 and matplotlib 3.11.

Datasets go under `data/`: Pascal VOC 2012 (downloaded by torchvision into `data/voc`), Cityscapes (manual download under its licence, `data/cityscapes`), the NYU Depth v2 labelled set (`data/nyu/nyu_depth_v2_labeled.mat`), LibriSpeech test-clean (downloaded into `data/librispeech`), Kodak (`data/kodak/kodim*.png`) and GSM8K (Hugging Face `datasets`).

Release assets are on a [file share](https://partage.imt.fr/index.php/s/C6twZ7Kn68GM7Lj). `bash scripts/fetch_assets.sh` downloads both (or only `checkpoints` or `umaps`), checks them against `scripts/SHA256SUMS` and unpacks them into `data/`:

- `urd_checkpoints_v1.tar` (300 MB): the Phi-aware codecs (q = 2 to 5, alpha = 2), the four intermediate vanilla anchors, the cheng2020 Phi-aware codec, the task-aware codecs and the nine variance heads. The checkpoints of the original alpha sweep (alpha = 0, 0.5, 1, 4) were not kept; its results are in `pareto_sweep_bmshj.csv`.
- `urd_umaps_v1.tar.gz` (350 MB): the per-pixel `U` maps used for the saliency-mask, BLIP and CLIP accuracies.

Run the scripts from `experiments/`; they write results to `data/downstream_results/` and figures to `figures/`, and document their options with `--help`. The analysis scripts in `experiments/` read plain `.csv`, so run `gunzip -k data/downstream_results/*.gz` first (the notebooks and `verify_claims.py` read the `.gz` files directly).

<details>
<summary>Claims, scripts and result files</summary>

| Claim (`verify_claims` id) | Paper | Notebook | Script (`experiments/`) | Result file |
|---|---|---|---|---|
| Prop. 1, Gaussian URD surface, R-D-P coincidence (3.2-a) | Sec. 3.1-3.2, Fig. 2, App. C | 01 | `../theory/check_theory_claims.py` | computed |
| Practical codecs at U = 0: Kodak, pixel noise, CDC, side of the calibrated bowl (4.3-b, 4.3-f, 4.3-g) | Sec. 3.2, 4 | 01 sec. 4 | `compressai_urd_kodak.py`, `kodak_pixel_noise.py`, `cdc_left_arm.py` | `kodak_results.pkl`, `kodak_pixel_noise.json`, `cdc_results_aux*.json` |
| Converses, envelope, 3-level quantiser, Lloyd-Max gap, Laplacian gap (3.3-a, 3.3-b, 3.4-a) | Sec. 3.3-3.4, App. A | 02 | `../theory/urd_demo.py`, `../theory/check_theory_claims.py` | computed |
| Decoder noise lowers mIoU within images; not separable from D (4.1-a to 4.1-d) | Sec. 4.1, Fig. 3 | 03 | `downstream_voc_seg.py` | `voc_seg.csv` |
| Spatial allocation, three patterns, illustrative image, Phi_fg (4.2-a to 4.2-g, 4.2-w, 4.2-x, 4.2-aa) | Sec. 4.2, Fig. 4, App. B | 03 sec. 2, 4 | `isolation_voc_spatial.py`, then `isolation_spatial_alt_phi.py` (adds the `Phi_*` columns) | `voc_isolation_spatial_300_aug.csv` |
| Continuous allocation at matched variance (4.2-h, 4.2-y) | Abstract, Sec. 4.2 | 03 sec. 3 | `isolation_voc_spatial.py --patterns uniform fg_only bg_only partial_r0.25 partial_r0.5 partial_r0.75` | `voc_isolation_continuous.csv` |
| cheng2020 replication (4.2-e, 4.2-i) | Sec. 4.2 | 03 sec. 5 | `isolation_voc_spatial.py --codec cheng2020` | `voc_isolation_cheng_300_aug.csv` |
| Saliency mask, BLIP, CLIP (4.2-j, 4.2-r, 4.2-s, 4.2-z) | Sec. 3.5, 4.2 | 03 sec. 5 | `predicted_saliency_analyze.py`, `isolation_voc_blip.py`, `isolation_voc_clip.py`, `isolation_voc_clipblip_analyze.py` | `voc_isolation_{blip,clip}_300.csv`, `voc_saliency_rembg_300.npz`, `voc_fg_masks_120.npz`, U maps (release asset) |
| Encodec + Whisper temporal allocation (4.3-a) | Sec. 4.3 | 03 sec. 5 | `isolation_audio_whisper.py` | `audio_isolation_whisper_300.csv` |
| SAM2 on Cityscapes and VOC (4.2-q) | Sec. 4.2, Fig. 5 | 03 sec. 5 (numbers only) | `isolation_cityscapes_sam2.py`, `isolation_voc_spatial_sam2.py`, `make_sam2_robustness_fig.py` | not in this release |
| NYU depth (4.2-t) | Sec. 4.2 | 03 sec. 5 (numbers only) | `isolation_nyu_depth.py`, `isolation_nyu_analyze.py` | not in this release |
| Decoder-side variance head (4.2-p) | | 03 sec. 6 | `finetune_bmshj_learnable_u.py`, `eval_learnable_u.py --renorm_target`, `compute_pfg_for_eval_images.py` | `learnable_u_eval_renorm_*.csv`, `learnable_u_pfg.csv` |
| Phi-aware codec vs densified baseline, alpha ablation, MS-SSIM, PSNR cost (4.2-k to 4.2-m, 4.2-v) | Sec. 1, 4.2 | 03 sec. 7 | `precompute_saliency_voctrain.py`, `finetune_bmshj_phi.py`, `finetune_bmshj_vanilla_intermediate.py`, `eval_pareto_sweep.py` | `pareto_sweep_bmshj_densevanilla.csv`, `pareto_sweep_bmshj.csv`, `pareto_msssim_baseline.csv` |
| Task-aware baseline (4.2-u) | | 03 sec. 7 | `finetune_bmshj_taskaware.py`, `eval_pareto_sweep.py --codecs codec_spec_taskaware.txt` | `pareto_sweep_taskaware.csv` |
| cheng2020 Phi-aware fine-tune, bit concentration (4.2-n, 4.2-o) | | 03 sec. 7 | `finetune_cheng2020_phi.py`, `eval_pareto_sweep.py --codecs codec_spec_cheng_n150.txt`, `measure_fg_bit_allocation.py` | `pareto_sweep_cheng_n150.csv`, `fg_bit_concentration.csv` |
| Whisper and GSM8K temperature sweeps (4.3-c, 4.3-c2, 4.3-d) | Sec. 1, 4.3 | 04 sec. 1-2 | `whisper_temperature_urd.py`, `whisper_recompute_u.py`, `llm_urd_gsm8k.py` | `whisper_temperature_urd_full.csv`, `llm_gsm8k_urd.csv` |
| CDC: MSE and LPIPS optima (4.3-e) | Sec. 4.3, Fig. 6 | 04 sec. 3 | `cdc_perception.py` | `cdc_perception_aux09.json` |
| Teaser figure | Fig. 1 | | `make_teaser_natural.py` (needs VOC and the Phi-aware checkpoint) | |

</details>

<details>
<summary>Commands used for the paper</summary>

```bash
cd experiments
# Continuous isolation (Sec. 4.2; notebook 03, section 3)
python isolation_voc_spatial.py --n_images 300 --qualities 2 4 6 --tau 0.4 0.8 1.6 --n_samples 10 \
    --patterns uniform fg_only bg_only partial_r0.25 partial_r0.5 partial_r0.75 \
    --out_csv ../data/downstream_results/voc_isolation_continuous.csv \
    --out_u_npz ../data/downstream_results/voc_isolation_continuous_U.npz
# Phi-aware fine-tune (q = 2 to 5), intermediate vanilla anchors, evaluation (notebook 03, section 7)
python precompute_saliency_voctrain.py --image_set train --res 512       # rembg environment
python finetune_bmshj_phi.py --quality 4 --alpha 2.0 --epochs 10 --batch 8 \
    --sal_npz ../data/downstream_results/voc_saliency_rembg_train_512.npz \
    --out ../data/codec_finetune/bmshj_q4_phi_a2.pth
python finetune_bmshj_vanilla_intermediate.py --init_quality 4 --lmbda <lambda> --epochs 10 --batch 8 \
    --out ../data/codec_finetune/bmshj_vanilla_q4.5.pth
python eval_pareto_sweep.py --codecs codec_spec_bmshj_densevanilla.txt --n_images 300 \
    --out_csv ../data/downstream_results/pareto_sweep_bmshj_densevanilla.csv
# cheng2020 (notebook 03, section 7)
python finetune_cheng2020_phi.py --quality 4 --alpha 2.0 --epochs 10 --batch 8 \
    --sal_npz ../data/downstream_results/voc_saliency_rembg_train_512.npz \
    --out ../data/codec_finetune/cheng_q4_phi_a2.pth
python eval_pareto_sweep.py --codecs codec_spec_cheng_n150.txt --n_images 150 --resize 512 \
    --out_csv ../data/downstream_results/pareto_sweep_cheng_n150.csv
python measure_fg_bit_allocation.py --quality 4 --n_images 150 --resize 512
# Task-aware baseline (notebook 03, section 7): beta in {0.3, 0.5, 0.7, 1.0}, lambda_task = 10, then one evaluation
# run that also re-scores the vanilla anchors and the Phi-aware codecs
python finetune_bmshj_taskaware.py --quality 2 --beta 0.5 --lambda_task 10 --epochs 10 --batch 4 \
    --out ../data/codec_finetune/bmshj_q2_task_b05_lt10.pth
python eval_pareto_sweep.py --codecs codec_spec_taskaware.txt --n_images 300 \
    --out_csv ../data/downstream_results/pareto_sweep_taskaware.csv
# Sampling-temperature probes (Sec. 4.3; notebook 04, sections 1-2)
python whisper_temperature_urd.py --n_utts 30 --n_samples 4 --max_new 224 \
    --out_csv ../data/downstream_results/whisper_temperature_urd_full.csv
python llm_urd_gsm8k.py --n_problems 30 --n_samples 4 --temps 0.1 0.5 1.0 1.5 --max_new 1024 \
    --out_csv ../data/downstream_results/llm_gsm8k_urd.csv
# Variance head (notebook 03, section 6): U_target in {0.02, 0.05, 0.1}, lambda_alloc in {0, 5, 20}
python finetune_bmshj_learnable_u.py --quality 4 --u_target 0.05 --lambda_alloc 5 --epochs 5 --batch 8 --out <ckpt>
python eval_learnable_u.py --quality 4 --ckpt <ckpt> --tag ut0.05_la5_renorm --renorm_target 0.05 \
    --n_images 150 --n_samples 8 --out_csv ../data/downstream_results/learnable_u_eval_renorm_4.csv
```

</details>

## Citation

```bibtex
@inproceedings{tartaglione2026uncertainty,
  title     = {Uncertainty as an Underconstrained Axis in Lossy Compression},
  author    = {Tartaglione, Enzo},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE). Datasets and pretrained models keep their own licences; the Encodec weights are CC-BY-NC 4.0.
