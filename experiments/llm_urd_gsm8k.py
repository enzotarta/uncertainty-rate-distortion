"""Temperature sweep of Qwen2.5-1.5B-Instruct on GSM8K. For each sample we log
correctness, the mean per-token entropy (U) and the entropy summed over the
answer tokens ('#### <number>', or, without a marker, the last five tokens that
contain a digit).
"""

import argparse
import csv
import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE     = Path(__file__).parent
OUT_DIR  = HERE.parent / "data" / "downstream_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEVICE   = torch.device("cuda:0")

ANS_RE = re.compile(r"####\s*(-?\d[\d,\.]*)")
NUM_RE = re.compile(r"-?\d[\d,\.]*")


def parse_gsm8k_answer(text):
    m = ANS_RE.search(text)
    if not m: return None
    s = m.group(1).replace(",", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def parse_pred_answer(text):
    """Find a numeric answer in model output. Prefer #### marker, else last number."""
    m = ANS_RE.search(text)
    if m:
        s = m.group(1).replace(",", "").rstrip(".")
        try: return float(s)
        except ValueError: pass
    # no marker: take the last number in the text
    nums = NUM_RE.findall(text)
    if not nums: return None
    s = nums[-1].replace(",", "").rstrip(".")
    try: return float(s)
    except ValueError: return None


def find_answer_token_ids(token_strs):
    """Boolean mask of the answer tokens: from the last token containing '#' to
    the end when the output has a '####' marker, otherwise the last five tokens
    that contain a digit."""
    n = len(token_strs)
    mask = [False] * n
    joined = "".join(token_strs)
    if "####" in joined:
        # Mark from the last token containing '#' to the end
        for i in range(n - 1, -1, -1):
            if "#" in token_strs[i]:
                for j in range(i, n): mask[j] = True
                break
        return mask
    # no marker: mark the last 5 tokens that contain digits
    cnt = 0
    for i in range(n - 1, -1, -1):
        if any(c.isdigit() for c in token_strs[i]):
            mask[i] = True
            cnt += 1
            if cnt >= 5: break
    return mask


@torch.no_grad()
def generate_with_logprobs(model, tok, prompt, T, max_new=256, seed=0):
    """Generate with temperature T, return:
      out_text : decoded continuation
      tok_ids  : list of generated token ids
      tok_strs : list of decoded token strings
      entropies: Shannon entropies (bits) of the T-scaled categorical distribution,
                 one per generation step.
    """
    torch.manual_seed(seed)
    inp = tok(prompt, return_tensors="pt").to(DEVICE)
    eos = tok.eos_token_id
    entropies = []
    gen_ids   = []
    past = None
    cur = inp.input_ids
    for step in range(max_new):
        out = model(cur, past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1, :].float()                # (V,)
        if T <= 1e-6:
            chosen = int(logits.argmax().item())
            ent = 0.0
        else:
            probs = F.softmax(logits / T, dim=-1)
            ent = float(-(probs * (probs.clamp_min(1e-30).log() / math.log(2))).sum().item())
            chosen = int(torch.multinomial(probs, num_samples=1).item())
        entropies.append(ent)
        gen_ids.append(chosen)
        if chosen == eos: break
        # Feed only the new token next step (KV cache holds the rest)
        cur = torch.tensor([[chosen]], device=DEVICE)
    out_text = tok.decode(gen_ids, skip_special_tokens=True)
    tok_strs = [tok.decode([t], skip_special_tokens=True) for t in gen_ids]
    return out_text, gen_ids, tok_strs, entropies


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_problems", type=int, default=100)
    ap.add_argument("--temps", type=float, nargs="+",
                    default=[0.1, 0.5, 1.0, 1.5])
    ap.add_argument("--n_samples", type=int, default=8)
    ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--out_csv", type=str,
                    default=str(OUT_DIR / "llm_gsm8k_urd.csv"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.n_problems, args.temps, args.n_samples, args.max_new = 4, [0.1, 1.0], 3, 128

    print(f"Loading {MODEL_ID}", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, use_safetensors=True
    ).to(DEVICE).eval()
    print("  loaded", flush=True)

    print("Loading GSM8K test", flush=True)
    ds = load_dataset("openai/gsm8k", "main", split="test")
    print(f"  {len(ds)} problems, using first {args.n_problems}", flush=True)

    csv_file = open(args.out_csv, "w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=[
        "problem_id", "T", "sample_idx", "n_tokens",
        "U_image", "Phi_answer", "n_answer_tokens",
        "pred_answer", "gold_answer", "correct", "completion"])
    writer.writeheader()

    for pi in range(args.n_problems):
        ex = ds[pi]
        question = ex["question"]
        gold = parse_gsm8k_answer(ex["answer"])
        if gold is None: continue

        # Chat-template prompt
        msgs = [{"role": "user",
                 "content": question + "\n\nThink step by step, then output the final numeric answer in the form: #### <number>"}]
        prompt = tok.apply_chat_template(msgs, tokenize=False,
                                          add_generation_prompt=True)

        for T in args.temps:
            for s in range(args.n_samples):
                out_text, gen_ids, tok_strs, ent = generate_with_logprobs(
                    model, tok, prompt, T, max_new=args.max_new,
                    seed=pi * 100 + int(T * 10) + s)
                ent = np.array(ent, dtype=np.float32)
                if len(ent) == 0: continue
                ans_mask = find_answer_token_ids(tok_strs)
                ans_mask = np.array(ans_mask, dtype=bool)[:len(ent)]
                pred = parse_pred_answer(out_text)
                correct = (pred is not None and abs(pred - gold) < 1e-6)
                writer.writerow(dict(
                    problem_id=pi, T=float(T), sample_idx=s,
                    n_tokens=int(len(ent)),
                    U_image=float(ent.mean()),
                    Phi_answer=float(ent[ans_mask].sum()) if ans_mask.any() else 0.0,
                    n_answer_tokens=int(ans_mask.sum()),
                    pred_answer="" if pred is None else f"{pred}",
                    gold_answer=f"{gold}",
                    correct=int(correct),
                    completion=out_text[:1500].replace("\n", "\\n").replace("\r", " "),
                ))
                csv_file.flush()
        if (pi + 1) % 5 == 0 or pi == 0:
            print(f"  problem {pi+1}/{args.n_problems}  gold={gold}  "
                  f"last_pred={pred}", flush=True)

    csv_file.close()
    print(f"Saved {args.out_csv}")


if __name__ == "__main__":
    main()
