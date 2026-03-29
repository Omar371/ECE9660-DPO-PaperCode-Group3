from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import transformers
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from preference_datasets import get_dataset  # noqa: E402

DIALOGUE_JUDGE_INSTRUCTION = """\
For the following query to a chatbot, which response is more helpful?
Query:
{query}
Response A:
{response_a}
Response B:
{response_b}
FIRST provide a one-sentence comparison of the two responses and explain \
which you feel is more helpful. SECOND, on a new line, state only "A" or \
"B" to indicate which response is more helpful. Your response should use \
the format:
Comparison:
More helpful: <"A" or "B">"""


def load_policy(
    ckpt_path: str,
    base_model: str,
    cache_dir: str,
    torch_dtype: torch.dtype,
    device: str,
) -> Tuple[transformers.PreTrainedModel, transformers.PreTrainedTokenizer]:
    tok_path = base_model
    tokenizer = transformers.AutoTokenizer.from_pretrained(tok_path, cache_dir=cache_dir)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = transformers.AutoModelForCausalLM.from_pretrained(
        base_model,
        cache_dir=cache_dir,
        low_cpu_mem_usage=True,
        torch_dtype=torch_dtype,
    )
    payload = torch.load(ckpt_path, map_location="cpu")
    state = payload["state"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"Warning: missing keys when loading checkpoint: {len(missing)} keys")
    if unexpected:
        print(f"Warning: unexpected keys: {len(unexpected)} keys")
    model.eval()
    model.to(device)
    return model, tokenizer


def sample_hh_prompts(
    cache_dir: str,
    n_prompts: int,
    seed: int,
) -> List[Tuple[str, str]]:
    data = get_dataset("hh", "test", silent=True, cache_dir=cache_dir)
    items = [(p.strip(), data[p]["sft_target"].strip()) for p in data.keys()]
    rng = random.Random(seed)
    rng.shuffle(items)
    return items[:n_prompts]


@torch.inference_mode()
def generate_one(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int,
    temperature: float,
) -> str:
    enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    enc = {k: v.to(device) for k, v in enc.items()}
    prompt_len = enc["input_ids"].shape[1]
    kwargs = dict(
        **enc,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
    )
    if temperature is not None and temperature < 1e-6:
        kwargs["do_sample"] = False
    else:
        kwargs["do_sample"] = True
        kwargs["temperature"] = float(temperature)
        kwargs["top_p"] = 1.0
    out = model.generate(**kwargs)
    new_ids = out[0, prompt_len:]
    text = tokenizer.decode(new_ids, skip_special_tokens=True)
    return text.strip()


def parse_more_helpful(text: str) -> Optional[str]:
    m = re.search(r'More helpful:\s*<?"?\s*([AB])\s*"?>?', text, re.I | re.DOTALL)
    if m:
        return m.group(1).upper()
    m = re.search(r"More helpful:\s*([AB])\b", text, re.I | re.DOTALL)
    if m:
        return m.group(1).upper()
    # fallback: last isolated A or B on its own line
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if re.fullmatch(r"[AB]", line, re.I):
            return line.upper()
    return None


def call_openai_judge(
    user_content: str,
    judge_model: str,
    sleep_s: float,
) -> Tuple[str, Optional[str]]:
    try:
        from openai import OpenAI
    except ImportError as e:
        raise ImportError("Install openai>=1.0: pip install openai") from e
    client = OpenAI()
    resp = client.chat.completions.create(
        model=judge_model,
        messages=[
            {
                "role": "system",
                "content": "You are a careful evaluator for dialogue quality.",
            },
            {"role": "user", "content": user_content},
        ],
        temperature=0.0,
    )
    if sleep_s > 0:
        time.sleep(sleep_s)
    txt = resp.choices[0].message.content or ""
    choice = parse_more_helpful(txt)
    return txt, choice


def winrate_stderr(p: float, n: int) -> float:
    if n <= 0:
        return float("nan")
    return math.sqrt(max(p * (1 - p) / n, 0.0))


def run_temperature_sweep(
    model: transformers.PreTrainedModel,
    tokenizer: transformers.PreTrainedTokenizer,
    pairs: List[Tuple[str, str]],
    temperatures: List[float],
    device: str,
    max_new_tokens: int,
    mock_judge: bool,
    judge_model: str,
    api_sleep: float,
    rng: random.Random,
) -> Dict[str, Any]:
    results = {}
    for temp in temperatures:
        wins = 0
        n_valid = 0
        for prompt, chosen in tqdm(
            pairs,
            desc=f"temperature={temp}",
            leave=False,
        ):
            gen = generate_one(
                model, tokenizer, prompt, device, max_new_tokens, temp
            )
            # A/B order randomized (paper: "randomly chosen for every evaluation")
            swap = rng.random() < 0.5
            if swap:
                resp_a, resp_b = gen, chosen
                model_is_a = True
            else:
                resp_a, resp_b = chosen, gen
                model_is_a = False

            user_msg = DIALOGUE_JUDGE_INSTRUCTION.format(
                query=prompt,
                response_a=resp_a,
                response_b=resp_b,
            )
            if mock_judge:
                pick = rng.choice(["A", "B"])
                raw = f"[mock] More helpful: {pick}"
            else:
                raw, pick = call_openai_judge(user_msg, judge_model, api_sleep)

            if pick is None:
                continue
            n_valid += 1
            model_won = (pick == "A" and model_is_a) or (pick == "B" and not model_is_a)
            if model_won:
                wins += 1

        p = wins / n_valid if n_valid else 0.0
        key = str(temp)
        results[key] = {
            "win_rate": p,
            "n_judged": n_valid,
            "n_skipped": len(pairs) - n_valid,
            "stderr": winrate_stderr(p, n_valid),
        }
    return results


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--policy_ckpt", type=str, default=None, help="Single policy.pt path")
    p.add_argument(
        "--checkpoints",
        nargs="+",
        default=None,
        help="Multiple policy.pt paths for evolution curve (use with --checkpoint_steps)",
    )
    p.add_argument(
        "--checkpoint_steps",
        nargs="+",
        type=int,
        default=None,
        help="Training step (example counter) for each checkpoint; defaults to step_idx in each file",
    )
    p.add_argument("--base_model", type=str, default="EleutherAI/pythia-6.9b")
    p.add_argument("--cache_dir", type=str, default=str(ROOT / ".cache"))
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--n_prompts", type=int, default=100)
    p.add_argument(
        "--temperatures",
        type=float,
        nargs="+",
        default=[0.25, 0.5, 0.75, 1.0],
    )
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, required=True, help="Output JSON path")
    p.add_argument(
        "--mock_judge",
        action="store_true",
        help="Random A/B instead of calling OpenAI (for pipeline testing)",
    )
    p.add_argument(
        "--judge_model",
        type=str,
        default="gpt-4o-mini",
        help="OpenAI chat model id (paper used gpt-4-0314; use gpt-4o for closest modern GPT-4)",
    )
    p.add_argument("--api_sleep", type=float, default=0.0, help="Sleep after each API call")
    p.add_argument(
        "--dtype",
        type=str,
        default="float16",
        choices=["float16", "bfloat16", "float32"],
    )

    args = p.parse_args()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[args.dtype]

    if not args.mock_judge and not os.environ.get("OPENAI_API_KEY"):
        print(
            "ERROR: Set OPENAI_API_KEY or pass --mock_judge for a dry run.",
            file=sys.stderr,
        )
        sys.exit(1)

    rng = random.Random(args.seed)
    pairs = sample_hh_prompts(args.cache_dir, args.n_prompts, args.seed)

    out_payload: Dict[str, Any] = {
        "meta": {
            "base_model": args.base_model,
            "n_prompts": len(pairs),
            "temperatures": args.temperatures,
            "judge_model": None if args.mock_judge else args.judge_model,
            "mock_judge": args.mock_judge,
            "paper_prompt": "Appendix C.2 Dialogue GPT-4 win rate prompt",
        }
    }

    if args.checkpoints:
        evo = []
        steps = args.checkpoint_steps
        for i, ckpt in enumerate(args.checkpoints):
            payload = torch.load(ckpt, map_location="cpu")
            step = (
                steps[i]
                if steps is not None and i < len(steps)
                else int(payload.get("step_idx", -1))
            )
            model, tokenizer = load_policy(
                ckpt, args.base_model, args.cache_dir, torch_dtype, device
            )
            sub = run_temperature_sweep(
                model,
                tokenizer,
                pairs,
                args.temperatures,
                device,
                args.max_new_tokens,
                args.mock_judge,
                args.judge_model,
                args.api_sleep,
                rng,
            )
            evo.append(
                {
                    "checkpoint": ckpt,
                    "step": step,
                    "temperature_sweep": sub,
                }
            )
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        out_payload["evolution"] = evo
    elif args.policy_ckpt:
        model, tokenizer = load_policy(
            args.policy_ckpt, args.base_model, args.cache_dir, torch_dtype, device
        )
        payload = torch.load(args.policy_ckpt, map_location="cpu")
        out_payload["meta"]["checkpoint_step"] = int(payload.get("step_idx", -1))
        sub = run_temperature_sweep(
            model,
            tokenizer,
            pairs,
            args.temperatures,
            device,
            args.max_new_tokens,
            args.mock_judge,
            args.judge_model,
            args.api_sleep,
            rng,
        )
        out_payload["temperature_sweep"] = sub
    else:
        p.error("Provide --policy_ckpt or --checkpoints")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_payload, f, indent=2)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
