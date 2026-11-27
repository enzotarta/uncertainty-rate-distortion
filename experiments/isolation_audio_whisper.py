"""Audio version of isolation_voc_spatial.py on LibriSpeech test-clean. Noise is
added to the continuous Encodec latent on speech frames only, silence frames
only, or everywhere (same total variance), and Whisper-tiny.en transcribes the
decoded audio. Speech frames are found from the per-frame energy. U_image is the
variance of the quantised latent over the draws, not of the waveform. Utterances
longer than Whisper's 30 s window or shorter than 0.5 s are skipped.
"""

import argparse
import csv
import glob
import os
import tarfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import soundfile as sf
import librosa
import torch
from transformers import EncodecModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

HERE      = Path(__file__).parent
OUT_DIR   = HERE.parent / "data" / "downstream_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LIBRI_ROOT = HERE.parent / "data" / "librispeech"
LIBRI_ROOT.mkdir(parents=True, exist_ok=True)

ENCODEC_CKPT = "facebook/encodec_24khz"
WHISPER_CKPT = "openai/whisper-tiny.en"
SR           = 24000
SR_WHISPER   = 16000
MAX_SEC      = 30.0     # Whisper's 30 s input window; longer utterances are skipped
N_SAMPLES    = 6
TAU_TARGETS  = [0.4, 0.8, 1.6]
N_UTTS       = 300
DEVICE       = torch.device("cuda:0")


def voice_activity_mask(waveform_np, frame_hop=320, energy_db=-40):
    """Per-frame VAD: True where short-time RMS exceeds threshold.
    waveform_np: (T,) float32 in [-1, 1]; returns bool [num_frames]
    where num_frames matches Encodec's downsampling stride."""
    T = waveform_np.shape[0]
    n_frames = T // frame_hop
    if n_frames == 0:
        return np.zeros(0, dtype=bool)
    e = waveform_np[:n_frames * frame_hop].reshape(n_frames, frame_hop)
    rms = np.sqrt(np.mean(e ** 2, axis=1) + 1e-12)
    rms_db = 20 * np.log10(rms + 1e-8)
    return rms_db > energy_db


def make_temporal_pattern(z, frame_mask, tau_base, pattern, rng):
    """z: (1, C, T) Encodec latent before quantisation.
    frame_mask: bool [T], True on voice-active frames.
    Returns noise tensor at z.shape, scaled by 1/sqrt(p) so total
    variance is held constant across patterns."""
    n = rng.normal(size=z.shape).astype(np.float32)
    noise = torch.from_numpy(n).to(z.device)
    if pattern == "uniform":
        return noise * tau_base
    if pattern == "voice_only":
        m = torch.from_numpy(frame_mask.astype(np.float32)).to(z.device)
        p = float(m.mean().item())
        if p < 1e-3: return noise * tau_base
        return noise * (tau_base / np.sqrt(p)) * m.view(1, 1, -1)
    if pattern == "silence_only":
        m = torch.from_numpy((~frame_mask).astype(np.float32)).to(z.device)
        p = float(m.mean().item())
        if p < 1e-3: return noise * tau_base
        return noise * (tau_base / np.sqrt(p)) * m.view(1, 1, -1)
    raise ValueError(pattern)


def normalise_text(s):
    """Lower-case, strip punctuation, collapse whitespace."""
    import re
    s = s.lower()
    s = re.sub(r"[^a-z' ]", " ", s)
    return " ".join(s.split())


def wer(ref, hyp):
    """Word error rate from the Levenshtein distance between word sequences."""
    ref = normalise_text(ref).split()
    hyp = normalise_text(hyp).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    R = len(ref); H = len(hyp)
    d = np.zeros((R+1, H+1), dtype=np.int32)
    for i in range(R+1): d[i, 0] = i
    for j in range(H+1): d[0, j] = j
    for i in range(1, R+1):
        for j in range(1, H+1):
            cost = 0 if ref[i-1] == hyp[j-1] else 1
            d[i, j] = min(d[i-1, j] + 1,
                          d[i, j-1] + 1,
                          d[i-1, j-1] + cost)
    return float(d[R, H] / R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_utts", type=int, default=N_UTTS)
    ap.add_argument("--tau", type=float, nargs="+", default=TAU_TARGETS)
    ap.add_argument("--n_samples", type=int, default=N_SAMPLES)
    ap.add_argument("--out_csv", type=str,
                    default=str(OUT_DIR / "audio_isolation_whisper.csv"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.n_utts, args.tau, args.n_samples = 4, [0.4, 1.6], 3

    print(f"Device {DEVICE}, tau {args.tau}, "
          f"n_samples {args.n_samples}, n_utts {args.n_utts}", flush=True)

    print(f"Loading Encodec ({ENCODEC_CKPT})", flush=True)
    encodec  = EncodecModel.from_pretrained(ENCODEC_CKPT, use_safetensors=True).to(DEVICE).eval()
    for p in encodec.parameters():
        p.requires_grad_(False)

    print(f"Loading Whisper ({WHISPER_CKPT})", flush=True)
    whisp_proc = WhisperProcessor.from_pretrained(WHISPER_CKPT)
    whisp = WhisperForConditionalGeneration.from_pretrained(WHISPER_CKPT, use_safetensors=True).to(DEVICE).eval()
    for p in whisp.parameters():
        p.requires_grad_(False)

    print(f"Loading LibriSpeech test-clean from {LIBRI_ROOT}", flush=True)
    tar_path = LIBRI_ROOT / "test-clean.tar.gz"
    extract_dir = LIBRI_ROOT / "LibriSpeech" / "test-clean"
    if not extract_dir.exists():
        if not tar_path.exists():
            print("  downloading test-clean.tar.gz (about 330 MB)", flush=True)
            urlretrieve("https://www.openslr.org/resources/12/test-clean.tar.gz",
                        tar_path)
        print("  extracting", flush=True)
        with tarfile.open(tar_path, "r:gz") as tf_:
            tf_.extractall(LIBRI_ROOT)
    flacs = sorted(glob.glob(str(extract_dir / "**" / "*.flac"), recursive=True))
    # (utt_id, flac_path, transcript) for every utterance with a transcript
    utts = []
    for fp in flacs:
        d = os.path.dirname(fp)
        utt_id = os.path.basename(fp).replace(".flac", "")
        # transcript file: <speaker>-<chapter>.trans.txt in same dir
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
    print(f"  {len(utts)} utterances loaded", flush=True)

    rng_idx = np.random.default_rng(0)
    keep = rng_idx.choice(len(utts), size=min(args.n_utts, len(utts)),
                          replace=False)
    keep.sort()

    csv_file = open(args.out_csv, "w", newline="")
    fieldnames = ["utt_id", "pattern", "tau_base", "sample_idx",
                  "U_image", "D", "WER", "p_fg",
                  "wer_clean", "duration_s", "n_frames"]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    rng_noise = np.random.default_rng(1)

    skipped = 0
    for n, idx in enumerate(keep):
        utt_id, flac_path, gt_text = utts[int(idx)]
        wav, sr = sf.read(flac_path, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SR:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
        wav = wav.astype(np.float32)
        if wav.shape[0] > int(MAX_SEC * SR):
            skipped += 1; continue  # Whisper would hear only the first 30 s
        if wav.shape[0] < SR // 2:                              # shorter than 0.5 s
            skipped += 1; continue

        # Voice-activity mask at Encodec frame rate (24 kHz / 320 = 75 Hz)
        vad = voice_activity_mask(wav)

        wav_t = torch.from_numpy(wav).unsqueeze(0).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            # pre-quantisation latent
            z = encodec.encoder(wav_t)                          # (1, C, T)
            T_frames = z.shape[-1]
            # Trim or pad the VAD mask to T_frames
            if len(vad) > T_frames:
                vad = vad[:T_frames]
            elif len(vad) < T_frames:
                vad = np.concatenate(
                    [vad, np.zeros(T_frames - len(vad), dtype=bool)])
            p_fg = float(vad.mean())

        # deterministic reconstruction
        with torch.no_grad():
            xq = encodec.quantizer.encode(z, None)
            z_q_clean = encodec.quantizer.decode(xq)
            wav_clean = encodec.decoder(z_q_clean).squeeze().cpu().numpy()
            wav_clean = wav_clean[:wav.shape[0]]
        # Whisper on the clean decode, resampled from 24 kHz to 16 kHz
        wav_clean_16k = librosa.resample(wav_clean.astype(np.float32),
                                         orig_sr=SR, target_sr=SR_WHISPER)
        winp = whisp_proc(wav_clean_16k, sampling_rate=SR_WHISPER,
                          return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            tok = whisp.generate(**winp, max_new_tokens=128)
        hyp_clean = whisp_proc.batch_decode(tok, skip_special_tokens=True)[0]
        wer_clean = wer(gt_text, hyp_clean)

        for tau_base in args.tau:
            for pattern in ["uniform", "voice_only", "silence_only"]:
                samples = []
                with torch.no_grad():
                    for _ in range(args.n_samples):
                        noise = make_temporal_pattern(z, vad, tau_base,
                                                     pattern, rng_noise)
                        z_noisy = z + noise
                        # Quantiser round trip (the waveform is decoded below)
                        xq2 = encodec.quantizer.encode(z_noisy, None)
                        z_q = encodec.quantizer.decode(xq2)
                        samples.append(z_q)
                    samples = torch.stack(samples, dim=0)  # (K, 1, C, T)

                U_image = float(samples.var(dim=0, unbiased=False).mean().item())

                for k in range(samples.shape[0]):
                    z_q_k = samples[k]
                    with torch.no_grad():
                        wav_hat = encodec.decoder(z_q_k).squeeze().cpu().numpy()
                        wav_hat = wav_hat[:wav.shape[0]]
                    D = float(np.mean((wav - wav_hat) ** 2))
                    wav_hat_16k = librosa.resample(wav_hat.astype(np.float32),
                                                   orig_sr=SR, target_sr=SR_WHISPER)
                    winp = whisp_proc(wav_hat_16k, sampling_rate=SR_WHISPER,
                                       return_tensors="pt").to(DEVICE)
                    with torch.no_grad():
                        tok = whisp.generate(**winp, max_new_tokens=128)
                    hyp = whisp_proc.batch_decode(tok, skip_special_tokens=True)[0]
                    wer_k = wer(gt_text, hyp)
                    writer.writerow(dict(
                        utt_id=utt_id, pattern=pattern,
                        tau_base=float(tau_base),
                        sample_idx=int(k),
                        U_image=float(U_image),
                        D=float(D),
                        WER=float(wer_k),
                        p_fg=p_fg,
                        wer_clean=float(wer_clean),
                        duration_s=float(wav.shape[0] / SR),
                        n_frames=int(T_frames),
                    ))
                csv_file.flush()

        if (n + 1) % 5 == 0 or n == 0:
            print(f"  utt {n+1}/{len(keep)}  T={T_frames}  "
                  f"p_voice={p_fg:.2f}  WER_clean={wer_clean:.3f}",
                  flush=True)

    csv_file.close()
    print(f"\nSaved {args.out_csv}, skipped {skipped} utterances")


if __name__ == "__main__":
    main()
