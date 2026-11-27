# URD axis on a pretrained diffusion model

A small demo that traces the URD axis on the pretrained `google/ddpm-cifar10-32` DDPM by sweeping an init-noise scale gamma. Fig. 6 of the paper varies the same kind of noise scale in the CDC codec; here the model is an unconditional DDPM with no compression, so no codec checkpoint is needed.

## Requirements

- Python 3.10 or later
- PyTorch (a GPU is about 10x faster than a CPU)
- The packages in `requirements.txt`
- About 150 MB of disk for the model checkpoint, downloaded from Hugging Face on the first run

No CIFAR-10 data is needed. The script makes its own sources: it runs deterministic DDIM (eta = 0, 50 steps) from Gaussian noise drawn with seed 42. Each reconstruction starts from the same noise plus gamma times fresh Gaussian noise, so gamma = 0 reproduces the source.

## Run

    pip install -r requirements.txt
    python urd_diffusion.py

With the default settings (3 sources, 4 samples per gamma, 9 values of gamma between 0 and 2) it takes about 2.5 minutes on one RTX A4500.

## Figure

`urd_diffusion.pdf` plots D and U against gamma on two axes:

- D, the MSE between the reconstructions and their source (left axis, blue);
- U, the per-pixel variance across the 4 reconstructions, averaged over pixels and sources (right axis, red).

At gamma = 0 both are zero, since the reverse process is deterministic. They rise together up to gamma = 1, the right arm of the bowl: more noise on the init moves the samples further from the source and further apart. Past gamma = 1 they level off and decrease slightly (in the reference run, U is 0.34 at gamma = 1 and 0.29 at gamma = 2).

The demo has no perceptual term. The MSE and LPIPS optima of the CDC diffusion codec are in Fig. 6 of the paper and in `notebooks/04_off_the_shelf.ipynb`; the CDC scripts are `experiments/cdc_left_arm.py` and `experiments/cdc_perception.py`, and they need the buggyyang/CDC_compression repository, its checkpoints and Kodak.
