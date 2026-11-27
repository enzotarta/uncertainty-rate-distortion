"""Recompute the per-token entropy of the Whisper temperature sweep from its logged transcripts.

whisper_temperature_urd.py originally computed U_audio from the scores returned by generate(),
which transformers has already divided by T and restricted to the 50 most likely tokens (its
default top-k, applied after Whisper's token suppression), and divided them by T again. The logged
U_audio column is therefore the entropy of softmax(s / T) with s = top50(z / T): the distribution
at temperature T^2 over the 50 most likely tokens.

This script teacher-forces each logged transcript through Whisper-tiny.en and adds the column
U_audio_fixed, the mean per-token entropy (bits) of softmax(z / T) over the full vocabulary, z being
the raw decoder logits. whisper_temperature_urd.py now logs this column directly.

To check that the token sequence is the one that was sampled, the logged quantity is recomputed for
the same tokens: it must match U_audio within REL_TOL (or ABS_TOL), and every token must be among
the sampler's 50 most likely tokens at its step. The canonical tokenisation of the transcript
usually passes. When it does not, the sampler picked a non-canonical BPE split or a special token
that the decoded text drops, or the decoder's clean-up removed a space before punctuation or a
contraction. The script then tries single edits of the canonical tokens (split one token, re-split
a pair of adjacent tokens, insert one special token, restore one removed space, merge two tokens)
and, failing that, a depth-first search over the tokenisations of the transcript. Rows without a
match, for instance transcripts cut at 500 characters in the CSV, get an empty U_audio_fixed;
greedy rows (T = 0) get 0. The CSV is rewritten in place.

    python whisper_recompute_u.py
"""

import argparse
import csv
import gzip
import io
import math
from pathlib import Path

import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

HERE = Path(__file__).parent
CSV_PATH = HERE.parent / "data" / "downstream_results" / "whisper_temperature_urd_full.csv.gz"
LIBRI = HERE.parent / "data" / "librispeech" / "LibriSpeech" / "test-clean"
TOP_K = 50                       # transformers' default top-k, used by the sampler
# The logged quantity is at temperature T^2, so the small differences between the logits of the
# original GPU run and of this CPU recompute are amplified at low T (up to 0.4% at T = 0.3).
REL_TOL, ABS_TOL = 1e-2, 1e-4
MAX_FORWARDS = 300               # depth-first search budget per row, in decoder passes
MAX_TOKEN_BYTES = 16             # pruning bound on the bytes a single token covers
LOG2 = math.log(2)

# transformers' clean_up_tokenization, applied by decode() when clean_up_tokenization_spaces is set
CLEANUP = [(b" .", b"."), (b" ?", b"?"), (b" !", b"!"), (b" ,", b","), (b" ' ", b"'"), (b" n't", b"n't"),
           (b" 'm", b"'m"), (b" 's", b"'s"), (b" 've", b"'ve"), (b" 're", b"'re")]
PENDING = [b" n", b" '", b" "]   # endings that a later token can still turn into a clean-up pattern
CLEANED_STARTS = (b".", b"?", b"!", b",", b"'", b"n't")


def clean(raw):
    for a, b in CLEANUP:
        raw = raw.replace(a, b)
    return raw


def matches(u, u_logged):
    return abs(u - u_logged) <= max(REL_TOL * u_logged, ABS_TOL)


def consumed(raw, target):
    """Length of the target prefix that the decoded bytes raw account for."""
    c = clean(raw)
    if target.startswith(c):
        return len(c)
    for p in PENDING:
        if c.endswith(p) and target.startswith(c[:-len(p)]):
            return len(c) - len(p)
    return len(c)


def compatible(raw, target, final):
    """Whether the decoded bytes raw (before clean-up) can still produce target."""
    c = clean(raw)
    if final:
        return c.strip() == target.strip()
    if target.startswith(c):
        return True
    return any(c.endswith(p) and target.startswith(c[:-len(p)]) for p in PENDING)


def byte_alphabet():
    """Byte-to-character table of the byte-level BPE vocabulary (as in GPT-2)."""
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def entropy_bits(logits):
    logp = torch.log_softmax(logits, dim=-1)
    p = logp.exp()
    return -(p * torch.nan_to_num(logp, neginf=0.0)).sum(-1) / LOG2


class Teacher:
    def __init__(self, model_name, device):
        self.proc = WhisperProcessor.from_pretrained(model_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_name).to(device).eval()
        self.device = device
        gc = self.model.generation_config
        self.prefix = [gc.decoder_start_token_id, gc.no_timestamps_token_id]
        self.eos = gc.eos_token_id
        self.suppress = torch.tensor(gc.suppress_tokens)
        self.begin_suppress = torch.tensor(gc.begin_suppress_tokens)
        char_to_byte = {ch: b for b, ch in byte_alphabet().items()}
        self.tok_bytes = {}
        for s, i in self.proc.tokenizer.get_vocab().items():
            if i < self.eos:
                self.tok_bytes[i] = bytes(char_to_byte[ch] for ch in s)
        self.bytes_tok = {b: i for i, b in self.tok_bytes.items()}

    @torch.no_grad()
    def encode(self, wav):
        feats = self.proc(wav, sampling_rate=16000, return_tensors="pt").input_features.to(self.device)
        return self.model.model.encoder(feats).last_hidden_state

    @torch.no_grad()
    def logits(self, enc, tokens):
        """Raw decoder logits after the decoder prompt and tokens, one row per position from the
        last prompt token on."""
        ids = torch.tensor([self.prefix + tokens], device=self.device)
        out = self.model(encoder_outputs=(enc,), decoder_input_ids=ids)
        return out.logits[0, len(self.prefix) - 1:].float().cpu()

    def processed(self, z, first_step, T):
        """The sampler's scores: suppressed tokens removed, divided by T, cut to the top 50."""
        s = z.clone()
        s[..., self.suppress] = -math.inf
        if first_step:
            s[..., self.begin_suppress] = -math.inf
        s = s / T
        kth = torch.topk(s, TOP_K, dim=-1).values[..., -1:]
        return s.masked_fill(s < kth, -math.inf)

    def scores(self, enc, seq, T):
        """Logged-style U, fixed U, and whether every token is in the sampler's top 50, for a full
        token sequence."""
        z = self.logits(enc, seq[:-1])[:len(seq)]
        s = torch.stack([self.processed(z[i], i == 0, T) for i in range(len(seq))])
        in_top = bool(torch.isfinite(s[torch.arange(len(seq)), torch.tensor(seq)]).all())
        logged = float(entropy_bits(s / T).mean())
        fixed = float(entropy_bits(z / T).mean())
        return logged, fixed, in_top

    def decoded(self, seq):
        return b"".join(self.tok_bytes.get(t, b"") for t in seq)

    def single_edits(self, enc, canon, n_tokens, T):
        """Sequences one edit away from the canonical tokens (without EOS) that have n_tokens
        tokens with EOS."""
        d = n_tokens - 1 - len(canon)
        out = []
        if d == 1:
            z = self.logits(enc, canon)
            space = self.bytes_tok.get(b" ")
            for i, t in enumerate(canon + [None]):
                s = self.processed(z[i], i == 0, T)
                out += [canon[:i] + [sp] + canon[i:] for sp in torch.nonzero(torch.isfinite(s)).flatten().tolist()
                        if sp > self.eos]
                if t is None:
                    continue
                b = self.tok_bytes.get(t, b"")
                for cut in range(1, len(b)):
                    a1, a2 = self.bytes_tok.get(b[:cut]), self.bytes_tok.get(b[cut:])
                    if a1 is not None and a2 is not None:
                        out.append(canon[:i] + [a1, a2] + canon[i + 1:])
                if space is not None and b.startswith(CLEANED_STARTS):
                    out.append(canon[:i] + [space] + canon[i:])
        elif d == 0:
            for i, t in enumerate(canon):
                b = self.tok_bytes.get(t, b"")
                alt = self.bytes_tok.get(b" " + b) if b.startswith(CLEANED_STARTS) else None
                if alt is not None:
                    out.append(canon[:i] + [alt] + canon[i + 1:])
            for i in range(len(canon) - 1):          # the same two tokens' bytes, split elsewhere
                pair = self.decoded(canon[i:i + 2])
                for cut in range(1, len(pair)):
                    a1, a2 = self.bytes_tok.get(pair[:cut]), self.bytes_tok.get(pair[cut:])
                    if a1 is not None and a2 is not None and [a1, a2] != canon[i:i + 2]:
                        out.append(canon[:i] + [a1, a2] + canon[i + 2:])
        elif d == -1:
            for i in range(len(canon) - 1):
                m = self.bytes_tok.get(self.decoded(canon[i:i + 2]))
                if m is not None:
                    out.append(canon[:i] + [m] + canon[i + 2:])
        return [c + [self.eos] for c in out]

    def search(self, enc, target, n_tokens, T, u_logged):
        """Depth-first search for a token sequence of length n_tokens that decodes to target.

        Candidates at each step are the sampler's top 50, the most probable first; a full sequence
        is accepted when its logged-style U matches u_logged. The logits of a prefix come from one
        decoder pass over the prefix followed by the canonical tokenisation of the rest of the
        transcript, and every position of that pass is cached, so the search costs about one pass
        per branch it explores. It gives up after MAX_FORWARDS passes."""
        cache = {}
        forwards = 0

        def next_logits(seq, raw):
            nonlocal forwards
            key = tuple(seq)
            if key not in cache:
                forwards += 1
                rest = target[consumed(raw, target):].decode("utf-8", errors="ignore")
                guess = self.proc.tokenizer(rest, add_special_tokens=False).input_ids
                full = (seq + guess)[:n_tokens - 1]
                z = self.logits(enc, full)
                for j in range(len(seq), len(full) + 1):
                    cache[tuple(full[:j])] = z[j]
            return cache[key]

        stack = [([], b"")]
        while stack:
            seq, raw = stack.pop()
            if forwards > MAX_FORWARDS:
                return None
            k = len(seq)
            if k == n_tokens:
                if compatible(raw, target, final=True):
                    logged, fixed, in_top = self.scores(enc, seq, T)
                    if in_top and matches(logged, u_logged):
                        return logged, fixed
                continue
            if len(target) - consumed(raw, target) > MAX_TOKEN_BYTES * (n_tokens - k):
                continue
            z = next_logits(seq, raw)
            s = self.processed(z, k == 0, T)
            cands = []
            for t in torch.nonzero(torch.isfinite(s)).flatten().tolist():
                score = float(s[t])
                if t == self.eos:
                    if k == n_tokens - 1 and compatible(raw, target, final=True):
                        cands.append((score, seq + [t], raw))
                elif t in self.tok_bytes:
                    new = raw + self.tok_bytes[t]
                    if k < n_tokens - 1 and compatible(new, target, final=False):
                        cands.append((score, seq + [t], new))
                elif k < n_tokens - 1:
                    cands.append((score, seq + [t], raw))    # special token, dropped by decode()
            for _, s2, r2 in sorted(cands, key=lambda c: c[0]):  # most probable ends on top of the stack
                stack.append((s2, r2))
        return None

    def recover(self, enc, target, n_tokens, T, u_logged):
        """(logged-style U, fixed U, how) for the sampled sequence, or None."""
        canon = self.proc.tokenizer(target.decode("utf-8"), add_special_tokens=False).input_ids
        seq = canon + [self.eos]
        if len(seq) == n_tokens:
            logged, fixed, in_top = self.scores(enc, seq, T)
            if in_top and matches(logged, u_logged):
                return logged, fixed, "canonical"
        best = None
        for seq in self.single_edits(enc, canon, n_tokens, T):
            if not compatible(self.decoded(seq), target, final=True):
                continue
            logged, fixed, in_top = self.scores(enc, seq, T)
            if in_top and matches(logged, u_logged):
                err = abs(logged - u_logged)
                if best is None or err < best[0]:
                    best = (err, logged, fixed)
        if best is not None:
            return best[1], best[2], "edit"
        found = self.search(enc, target, n_tokens, T, u_logged)
        return None if found is None else (found[0], found[1], "search")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(CSV_PATH))
    ap.add_argument("--libri_root", default=str(LIBRI))
    ap.add_argument("--model", default="openai/whisper-tiny.en")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    with gzip.open(args.csv, "rt", newline="") as fh:
        reader = csv.DictReader(fh)
        fields, rows = reader.fieldnames, list(reader)
    teacher = Teacher(args.model, torch.device(args.device))
    root = Path(args.libri_root)

    counts = {"greedy": 0, "canonical": 0, "edit": 0, "search": 0, "none": 0}
    rel_errs = []
    enc, enc_utt = None, None
    for n, row in enumerate(rows):
        T = float(row["T"])
        if T <= 0:
            row["U_audio_fixed"] = "0.0"          # greedy decoding: entropy 0, as in U_audio
            counts["greedy"] += 1
            continue
        if row["utt_id"] != enc_utt:
            enc_utt = row["utt_id"]
            spk, chap, _ = enc_utt.split("-")
            wav, sr = sf.read(root / spk / chap / f"{enc_utt}.flac", dtype="float32")
            assert sr == 16000
            enc = teacher.encode(wav)
        u_logged = float(row["U_audio"])
        target = row["hyp"].replace("\\n", "\n").encode("utf-8")
        result = teacher.recover(enc, target, int(row["n_tokens"]), T, u_logged)
        if result is None:
            row["U_audio_fixed"] = ""
            counts["none"] += 1
        else:
            logged, fixed, how = result
            row["U_audio_fixed"] = f"{fixed:.6g}"
            counts[how] += 1
            rel_errs.append(abs(logged - u_logged) / max(u_logged, 1e-12))
        if (n + 1) % 50 == 0:
            print(f"  {n + 1}/{len(rows)} {counts}", flush=True)

    out_fields = list(fields)
    if "U_audio_fixed" not in out_fields:
        out_fields.insert(out_fields.index("U_audio") + 1, "U_audio_fixed")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=out_fields, lineterminator="\r\n")
    writer.writeheader()
    writer.writerows(rows)
    with open(args.csv, "wb") as fh, gzip.GzipFile(filename="", fileobj=fh, mode="wb", mtime=0) as gz:
        gz.write(buf.getvalue().encode("utf-8"))
    errs = sorted(rel_errs)
    print(f"{counts}; relative error of the recomputed U_audio: median {errs[len(errs) // 2]:.1e}, "
          f"max {errs[-1]:.1e}; wrote {args.csv}")


if __name__ == "__main__":
    main()
