"""Whisper-tiny.en on LibriSpeech test-clean at several sampling temperatures,
--n_samples decodes per (utterance, T). Utterances longer than Whisper's 30 s window or
shorter than 0.5 s are skipped.

Logs WER and two per-token entropies (bits), averaged over the generated tokens:
  U_audio_fixed  entropy of softmax(z / T) over the full vocabulary, z the raw decoder logits;
  U_audio        entropy of softmax(s / T), s the scores transformers returns, which are already
                 divided by T and cut to the 50 most likely tokens: the distribution at
                 temperature T^2 over those 50 tokens. Kept so that the numbers in the paper
                 reproduce.
In the released whisper_temperature_urd_full.csv.gz, U_audio_fixed was computed by
whisper_recompute_u.py.
"""

import argparse
import csv
import glob
import math
import os
import re
import tarfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import soundfile as sf
import librosa
import torch
import torch.nn.functional as F
from transformers import WhisperForConditionalGeneration, WhisperProcessor

HERE       = Path(__file__).parent
OUT_DIR    = HERE.parent / "data" / "downstream_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LIBRI_ROOT = HERE.parent / "data" / "librispeech"

WHISPER_CKPT = "openai/whisper-tiny.en"
SR_WHISPER   = 16000
MAX_SEC      = 30.0     # Whisper's 30 s input window; longer utterances are skipped
DEVICE       = torch.device("cuda:0")
TOP_K        = 50       # transformers' default top-k for sampling, made explicit


def normalise_text(s):
    s = s.lower()
    s = re.sub(r"[^a-z' ]", " ", s)
    return " ".join(s.split())


def wer(ref, hyp):
    ref = normalise_text(ref).split()
    hyp = normalise_text(hyp).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    R, H = len(ref), len(hyp)
    d = np.zeros((R + 1, H + 1), dtype=np.int32)
    for i in range(R + 1): d[i, 0] = i
    for j in range(H + 1): d[0, j] = j
    for i in range(1, R + 1):
        for j in range(1, H + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i, j] = min(d[i - 1, j] + 1,
                          d[i, j - 1] + 1,
                          d[i - 1, j - 1] + cost)
    return float(d[R, H] / R)


def entropy_bits(logits):
    logp = F.log_softmax(logits, dim=-1)
    return float(-(logp.exp() * torch.nan_to_num(logp, neginf=0.0)).sum() / math.log(2))


@torch.no_grad()
def whisper_generate_with_entropy(whisp, whisp_proc, wav_16k, T, max_new=128, seed=0):
    """Generate with sampling temperature T on a single utterance. Returns the text and,
    per generated token, (entropy of softmax(z / T), entropy of softmax(scores / T)) in bits.
    For T = 0 the decoding is greedy and all entropies are zero.
    """
    torch.manual_seed(seed)
    inp = whisp_proc(wav_16k, sampling_rate=SR_WHISPER,
                     return_tensors="pt").to(DEVICE)
    if T <= 1e-6:
        out = whisp.generate(
            **inp, max_new_tokens=max_new, do_sample=False,
            output_scores=True, return_dict_in_generate=True,
        )
        ents = [(0.0, 0.0)] * len(out.scores)
    else:
        out = whisp.generate(
            **inp, max_new_tokens=max_new, do_sample=True,
            temperature=float(T), top_k=TOP_K,
            output_scores=True, output_logits=True, return_dict_in_generate=True,
        )
        ents = [(entropy_bits(z[0].float() / T), entropy_bits(s[0].float() / T))
                for z, s in zip(out.logits, out.scores)]       # raw logits, processed scores
    text = whisp_proc.batch_decode(out.sequences,
                                    skip_special_tokens=True)[0]
    return text, ents


def load_librispeech_test_clean():
    """(utt_id, flac path, transcript) for LibriSpeech test-clean, downloading and extracting it
    under data/librispeech if it is not there."""
    extract_dir = LIBRI_ROOT / "LibriSpeech" / "test-clean"
    if not extract_dir.exists():
        LIBRI_ROOT.mkdir(parents=True, exist_ok=True)
        tar_path = LIBRI_ROOT / "test-clean.tar.gz"
        if not tar_path.exists():
            print("  downloading test-clean.tar.gz (about 330 MB)", flush=True)
            urlretrieve("https://www.openslr.org/resources/12/test-clean.tar.gz",
                        tar_path)
        print("  extracting", flush=True)
        with tarfile.open(tar_path, "r:gz") as tf_:
            tf_.extractall(LIBRI_ROOT)
    flacs = sorted(glob.glob(str(extract_dir / "**" / "*.flac"),
                              recursive=True))
    utts = []
    for fp in flacs:
        d = os.path.dirname(fp)
        utt_id = os.path.basename(fp).replace(".flac", "")
        speaker, chapter, _ = utt_id.split("-")
        trans_file = os.path.join(d, f"{speaker}-{chapter}.trans.txt")
        gt_text = None
        with open(trans_file) as fh:
            for line in fh:
                if line.startswith(utt_id):
                    gt_text = line.split(maxsplit=1)[1].strip()
                    break
        if gt_text:
            utts.append((utt_id, fp, gt_text))
    return utts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_utts", type=int, default=30)
    ap.add_argument("--temps", type=float, nargs="+",
                    default=[0.0, 0.3, 0.7, 1.0, 1.5])
    ap.add_argument("--n_samples", type=int, default=4)
    ap.add_argument("--max_new", type=int, default=128)
    ap.add_argument("--out_csv", type=str,
                    default=str(OUT_DIR / "whisper_temperature_urd.csv"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.n_utts, args.temps, args.n_samples = 4, [0.0, 1.0], 2

    print(f"Loading Whisper ({WHISPER_CKPT})", flush=True)
    whisp_proc = WhisperProcessor.from_pretrained(WHISPER_CKPT)
    whisp = WhisperForConditionalGeneration.from_pretrained(
        WHISPER_CKPT, use_safetensors=True
    ).to(DEVICE).eval()
    print("  loaded", flush=True)

    utts = load_librispeech_test_clean()
    print(f"  {len(utts)} utterances", flush=True)

    rng = np.random.default_rng(0)
    keep = rng.choice(len(utts), size=min(args.n_utts, len(utts)),
                       replace=False)
    keep.sort()

    csv_file = open(args.out_csv, "w", newline="")
    fieldnames = ["utt_id", "T", "sample_idx", "n_tokens",
                  "U_audio", "U_audio_fixed", "WER", "wer_clean", "duration_s",
                  "hyp", "gt"]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    for n, idx in enumerate(keep):
        utt_id, flac_path, gt_text = utts[int(idx)]
        wav, sr = sf.read(flac_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SR_WHISPER:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=SR_WHISPER)
        wav = wav.astype(np.float32)
        if wav.shape[0] > int(MAX_SEC * SR_WHISPER):
            continue        # Whisper would hear only the first 30 s
        if wav.shape[0] < SR_WHISPER // 2:
            continue

        # Greedy "clean" reference WER for this utterance
        clean_text, _ = whisper_generate_with_entropy(
            whisp, whisp_proc, wav, T=0.0,
            max_new=args.max_new, seed=0)
        wer_clean = wer(gt_text, clean_text)

        for T in args.temps:
            for s in range(args.n_samples):
                seed = n * 1000 + int(T * 100) + s
                hyp_text, ents = whisper_generate_with_entropy(
                    whisp, whisp_proc, wav, T=T,
                    max_new=args.max_new, seed=seed)
                wer_T = wer(gt_text, hyp_text)
                ents_arr = np.array(ents, dtype=np.float32).reshape(-1, 2)
                writer.writerow(dict(
                    utt_id=utt_id, T=float(T), sample_idx=s,
                    n_tokens=int(len(ents_arr)),
                    U_audio=float(ents_arr[:, 1].mean()) if len(ents_arr) else 0.0,
                    U_audio_fixed=float(ents_arr[:, 0].mean()) if len(ents_arr) else 0.0,
                    WER=float(wer_T),
                    wer_clean=float(wer_clean),
                    duration_s=float(wav.shape[0] / SR_WHISPER),
                    hyp=hyp_text[:500].replace("\n", "\\n").replace("\r", " "),
                    gt=gt_text[:500].replace("\n", "\\n").replace("\r", " "),
                ))
                csv_file.flush()

        if (n + 1) % 5 == 0 or n == 0:
            print(f"  utt {n+1}/{len(keep)}  WER_clean={wer_clean:.3f}",
                  flush=True)

    csv_file.close()
    print(f"Saved {args.out_csv}")


if __name__ == "__main__":
    main()
