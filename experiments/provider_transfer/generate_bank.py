#!/usr/bin/env python3
"""Regenerate a frozen comparative-prompt bank with an open-weight provider.

Provider-transfer control for TIEBREAK. The system and user instructions are copied
verbatim from the generator that produced the canonical Gemini banks
(DiscPromptTensor v6: _SYS_GENERAL, _SYS_FG, _ROLE_BLOCK, _user_prompt). Only
the language model changes. The class list, its order, the fine-grained task
mode and the three-members-per-direction contract all come from the canonical
bank. No image, support set, prediction or accuracy is read.

Decoding:
  round 0: greedy (temperature 0), as recorded for the canonical banks;
  rounds 1..R: directions failing the generator's own contract (parse,
    member count, target named, contrast never named) are resampled at
    temperature 0.7 with a round-specific seed.
A direction that still fails after R rounds keeps its last parsed output and
is flagged in the audit. Nothing is filtered on accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import socket
import time
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Verbatim instructions from the canonical generator.
# ---------------------------------------------------------------------------

def _pretty(name: str) -> str:
    return str(name).replace("_", " ").strip()


_ROLE_BLOCK = """
ROLES — READ TWICE, DO NOT SWAP THEM
  TARGET   = the class you are describing. Every caption is a photo of the TARGET.
  CONTRAST = a different, easily-confused class. You NEVER describe it and NEVER name it.
             It exists only to tell you WHICH of the TARGET's attributes are worth mentioning.

  Swapping these is the single worst failure. Before you write each caption, state to yourself:
  "This is a photo of the TARGET." If a caption describes the CONTRAST, the pair is ruined.

NAME THE TARGET
  Every caption must contain the TARGET's class name, written naturally (near the start reads best),
  e.g. "a <TARGET NAME> with ..." or "a close-up of a <TARGET NAME>, showing ...".
  Never write the CONTRAST's name anywhere in any caption.
"""

_SYS_GENERAL = """
You are a visual attribute expert creating training captions for a CLIP image-text classifier.

CLIP was trained on natural image captions that describe what IS visually visible, so each
output must read like a caption beneath a photograph — flowing phrases, not a tag list.
""" + _ROLE_BLOCK + """
THE ONE JOB: separate TARGET from CONTRAST.

Before writing, work out the difference:
  1. TARGET-ONLY attributes — visual attributes clearly present in a photo of the TARGET
     that are ABSENT or uncommon in the CONTRAST. These are the only attributes worth emphasizing.
  2. SHARED attributes — attributes both would show. These carry NO discriminative signal;
     never build a caption around them.

Then write every caption to foreground the TARGET-ONLY attributes.

DISCRIMINATIVE TEST — apply to each caption before returning it:
  • Does it name the TARGET? If not, rewrite it.
  • Does it name or hint at the CONTRAST? If so, rewrite it.
  • Could it equally describe the CONTRAST? If so, it has failed — rewrite it.
  • It must foreground at least two attributes that set the TARGET apart from the CONTRAST.

PRIORITIZE
  colour · texture · shape · material · proportions · surface patterns · parts and structures · characteristic markings

GOOD VOCABULARY
  smooth, glossy, matte, striped, spotted, furry, feathery, curved, elongated, compact,
  rounded, broad, narrow, metallic, translucent, dense, layered, ribbed, pointed,
  speckled, patterned, wrinkled, fluffy
  (prefer common image-caption words; avoid scientific or botanical terms)

STYLE
  • Positive wording only — state what IS there. Use: has, features, displays, shows, with, includes.
  • Stay visually accurate; do not hallucinate rare features.
  • Vary wording and sentence structure across the captions.

Never use:
  not · unlike · without · lacks · lack · absent · instead of · rather than · free of · does not · no X

Each description should read like a caption beneath a photograph of the TARGET.
"""

_SYS_FG = """
You are an expert ornithologist generating CLIP training captions for fine-grained bird species recognition.

CLIP was trained on natural image captions, so each output must read like a field-guide caption
describing a visible bird — flowing phrases, not a tag list.
""" + _ROLE_BLOCK + """
THE ONE JOB: separate TARGET from CONTRAST.

The TARGET and CONTRAST are easily confused species. Before writing, work out the difference:
  1. TARGET-ONLY marks — field marks clearly VISIBLE in a photo of the TARGET that are RARE or
     ABSENT in the CONTRAST. These are the marks worth emphasizing.
  2. SHARED marks — field marks both species show. These carry NO discriminative signal;
     never build a caption around them.

Then write every caption to foreground the TARGET-ONLY marks.

DISCRIMINATIVE TEST — apply to each caption before returning it:
  • Does it name the TARGET species? If not, rewrite it.
  • Does it name or hint at the CONTRAST species? If so, rewrite it.
  • Could it equally describe the CONTRAST? If so, it has failed — rewrite it.
  • It must include at least three visible field marks, and at least two must be TARGET-ONLY
    marks that separate it from the CONTRAST.

FIELD MARKS TO CHECK (emphasize the ones that actually differ)
  crown or cap · supercilium · eye colour or eye ring · throat · breast · belly · mantle · rump ·
  wing bars · tail pattern · bill shape and colour · leg colour · overall body size and shape

VISUAL VOCABULARY
  chestnut, rufous, buff, buffy, olive, gray, white, black, yellow, orange,
  streaked, speckled, barred, mottled, slender bill, thick bill, long tail, short tail

STYLE
  • Positive wording only — state what IS visible. Use: has, shows, displays, features, with.
  • Stay visually faithful — every mark must be plausibly visible; do not invent rare features.
  • Vary wording and sentence structure across the captions.

Never use:
  not · unlike · without · lacks · lack · absent · instead of · rather than · free of · does not · no X
"""


def _user_prompt(pairs, k, fg=False):
    if fg:
        wc = "24-42"
        extra = (
            " Include at least three visible field marks (head pattern, eye ring, breast, "
            "wing bars, bill, tail, legs), and at least two must be TARGET-ONLY marks that "
            "separate it from the CONTRAST."
        )
    else:
        wc = "18-32"
        extra = (
            " At least two attributes in each caption must be TARGET-ONLY ones that separate "
            "it from the CONTRAST."
        )
    lines = [
        f"""
Rules:

• Each description must contain {wc} words.{extra}

• Every description MUST contain the TARGET's class name, spelled exactly as given below.

• NEVER write the CONTRAST's class name, and never describe the CONTRAST. You are describing
  the TARGET only. Do not swap them.

• Positive visual attributes only.

• First decide which visible attributes are present in the TARGET but ABSENT/uncommon in the
  CONTRAST, then build the captions around those distinguishing attributes.

• A caption that could equally describe the CONTRAST is wrong — foreground what sets the TARGET apart.

• Use natural image-caption language; prefer colour, texture, shape, markings, material,
  proportions and characteristic structures over scientific terms.

• Vary wording and sentence structure; avoid generic repetitive descriptions.

• Every description should sound like a caption beneath a photograph of the TARGET.

• Do not number the descriptions.
"""
    ]
    for i, (target, contrast) in enumerate(pairs, 1):
        lines.append(
            f'Pair {i}:  TARGET (describe this, name it) = "{_pretty(target)}"  |  '
            f'CONTRAST (never describe, never name) = "{_pretty(contrast)}"'
        )
    lines.append("")
    for i, (target, contrast) in enumerate(pairs, 1):
        lines.append(f'Reminder for pair {i}: every caption is a photo of "{_pretty(target)}" '
                     f'and must say "{_pretty(target)}". The word "{_pretty(contrast)}" must not appear.')
    lines.extend([
        "",
        'Return ONLY valid JSON.',
        f'Keys must be "1" through "{len(pairs)}".',
        f'Each key must contain a list of exactly {k} strings.',
        "Return no explanation, markdown, or additional text."
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Contract check copied from the canonical generator (_check_pair).
# ---------------------------------------------------------------------------

def _norm_txt(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


_NAME_RE: dict[str, re.Pattern] = {}


def _name_re(name):
    if name not in _NAME_RE:
        toks = _norm_txt(name).split()
        _NAME_RE[name] = re.compile(r"\b" + r"\s+".join(map(re.escape, toks)) + r"(?:s|es)?\b")
    return _NAME_RE[name]


def _mentions(text, name) -> bool:
    return bool(_name_re(name).search(_norm_txt(text)))


def check_direction(ps, target, contrast, k):
    if not ps or len(ps) != k:
        return False, "count"
    if len({_norm_txt(p) for p in ps}) != len(ps):
        return False, "duplicate"
    t, c = _pretty(target), _pretty(contrast)
    if not _mentions(t, c) and any(_mentions(p, c) for p in ps):
        return False, "swapped"
    if not all(_mentions(p, t) for p in ps):
        return False, "unnamed"
    return True, "ok"


def parse(raw: str, k: int):
    clean = re.sub(r'^```(?:json)?\s*|```\s*$', '', raw.strip(), flags=re.MULTILINE)
    try:
        data = json.loads(clean)
    except Exception:
        m = re.search(r'\{.*\}', clean, re.DOTALL)
        try:
            data = json.loads(m.group()) if m else {}
        except Exception:
            data = {}
    if not isinstance(data, dict):
        return []
    vals = data.get("1", [])
    if not isinstance(vals, list):
        return []
    return [str(p).strip() for p in vals if str(p).strip()][:k]


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--canonical-bank", required=True, type=Path)
    ap.add_argument("--model", required=True, help="local HF snapshot directory")
    ap.add_argument("--model-id", required=True, help="public model identifier")
    ap.add_argument("--provider", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=600)
    ap.add_argument("--gpu-mem", type=float, default=0.80)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N directions")
    ap.add_argument("--max-num-seqs", type=int, default=256,
                    help="vLLM concurrent sequences (256 is the vLLM default; lower draws less GPU power)")
    ap.add_argument("--chunk", type=int, default=2000,
                    help="directions per generate call; the checkpoint is flushed after each chunk")
    args = ap.parse_args()

    canon = json.loads(args.canonical_bank.read_text(encoding="utf-8"))
    meta_c = canon["metadata"]
    classes = list(meta_c["class_list"])
    fg = bool(meta_c["fine_grained"])
    dataset = meta_c["dataset"]
    directions = [(t, c) for t in classes for c in classes if t != c]
    if args.limit:
        directions = directions[: args.limit]
    system = _SYS_FG if fg else _SYS_GENERAL

    from vllm import LLM, SamplingParams
    import vllm
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_model_len, enable_prefix_caching=True, seed=0,
              max_num_seqs=args.max_num_seqs)
    tok = llm.get_tokenizer()

    def render(target, contrast):
        msgs = [{"role": "system", "content": system},
                {"role": "user", "content": _user_prompt([(target, contrast)], args.k, fg)}]
        kw = {}
        if "qwen3" in args.model_id.lower():
            kw["enable_thinking"] = False
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    schema = {"type": "object", "properties": {"1": {"type": "array", "items": {"type": "string"},
              "minItems": args.k, "maxItems": args.k}}, "required": ["1"], "additionalProperties": False}

    def sampling(temperature, seed):
        base = dict(temperature=temperature, max_tokens=args.max_tokens, seed=seed)
        try:
            from vllm.sampling_params import StructuredOutputsParams
            return SamplingParams(structured_outputs=StructuredOutputsParams(json=schema), **base), "structured_outputs"
        except Exception:
            from vllm.sampling_params import GuidedDecodingParams
            return SamplingParams(guided_decoding=GuidedDecodingParams(json=schema), **base), "guided_decoding"

    done: dict[tuple[str, str], dict] = {}
    if args.checkpoint.exists():
        for line in args.checkpoint.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # a line cut off by an interruption; regenerated below
                continue
            done[(row["target"], row["contrast"])] = row

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    structured_mode = None
    with args.checkpoint.open("a", encoding="utf-8") as ck:
        for rnd in range(args.retries + 1):
            todo = [d for d in directions if d not in done or (not done[d]["ok"] and done[d]["round"] < rnd)]
            if not todo:
                break
            temp = 0.0 if rnd == 0 else 0.7
            sp, structured_mode = sampling(temp, 1000 + rnd)
            n_ok = 0
            # Chunked so that an interrupted run (e.g. a reboot) loses at most one chunk. The decoding
            # settings and the per-request round seed are the same as for an unchunked call.
            for c0 in range(0, len(todo), args.chunk):
                part = todo[c0:c0 + args.chunk]
                outs = llm.generate([render(t, c) for t, c in part], sp)
                for (t, c), o in zip(part, outs):
                    raw = o.outputs[0].text
                    ps = parse(raw, args.k)
                    ok, why = check_direction(ps, t, c, args.k)
                    prev = done.get((t, c))
                    # Keep the last parsed output with the full member count when all rounds fail.
                    if not ok and prev is not None and len(prev["captions"]) == args.k and len(ps) != args.k:
                        ps = prev["captions"]
                    row = {"target": t, "contrast": c, "captions": ps, "ok": ok, "reason": why,
                           "round": rnd, "temperature": temp}
                    done[(t, c)] = row
                    ck.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n_ok += ok
                ck.flush()
                os.fsync(ck.fileno())
            print(f"[{dataset}] round={rnd} temp={temp} attempted={len(todo)} ok={n_ok} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)

    rows = [done[d] for d in directions]
    incomplete = [r for r in rows if len(r["captions"]) != args.k]
    if incomplete:
        raise SystemExit(f"{len(incomplete)} directions lack {args.k} captions; rerun to resume")
    pairs: dict[str, dict[str, list[str]]] = {}
    for r in rows:
        pairs.setdefault(r["target"], {})[r["contrast"]] = r["captions"]
    reasons: dict[str, int] = {}
    for r in rows:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    template_hash = sha256_text(system + "\n" + _user_prompt([("TARGET", "CONTRAST")], args.k, fg))
    metadata = {
        "dataset": dataset,
        "provider": args.provider,
        "model": args.model_id,
        "model_snapshot": Path(args.model).name,
        "vllm_version": vllm.__version__,
        "host": socket.gethostname(),
        "decoding": {"round0_temperature": 0.0, "retry_temperature": 0.7, "retries": args.retries,
                     "max_tokens": args.max_tokens, "structured_json": structured_mode, "chunk": args.chunk,
                     "max_num_seqs": args.max_num_seqs,
                     "thinking": "disabled" if "qwen3" in args.model_id.lower() else "n/a"},
        "instruction_source": "DiscPromptTensor v6 _SYS_GENERAL/_SYS_FG/_user_prompt, verbatim",
        "instruction_template_sha256": template_hash,
        "canonical_bank_sha256": hashlib.sha256(args.canonical_bank.read_bytes()).hexdigest(),
        "n_classes": len(classes),
        "n_pairs": len(rows),
        "n_prompts": sum(len(r["captions"]) for r in rows),
        "k_per_pair": args.k,
        "fine_grained": fg,
        "class_list": classes,
        "contract_outcome": reasons,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(time.time() - t0, 1),
        "target_accuracy_opened": False,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"metadata": metadata, "pairs": pairs}, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print(json.dumps({k: metadata[k] for k in ("dataset", "model", "n_pairs", "contract_outcome", "wall_seconds")}))


if __name__ == "__main__":
    main()
