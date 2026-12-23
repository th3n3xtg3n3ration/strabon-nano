"""
Talk to a trained model, run the code it writes and record your preferences.

    python -m strabon.align.chat --project configs/smoke.json
    python -m strabon.align.chat --model out/smoke/dpo/<key>/model

Commands: /yeni new conversation, /calistir run the last code block,
/sec show two answers and pick the better one, /cik leave.

What you pick with /sec is saved to data/human_pairs.jsonl. The reward and dpo
stages read that file, which makes the feedback human (RLHF), not only AI.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from .generate import SYSTEM
from .quality import code_blocks
from .records import Writer, record_id


def champion(project_path: str) -> str:
    from strabon.harness.errors import HarnessError
    from strabon.harness.project import load
    project = load(project_path)
    for name, stage in project.stages.items():
        found = project.folder(name) / "champion.json"
        if stage.kind.name == "evaluate" and found.exists():
            return json.loads(found.read_text())["model"]
    raise HarnessError("no-champion", f"{project.name} has no finished evaluate stage",
                       "apply the project first, or pass --model")


def stream(model, tokenizer, messages: list[dict], max_tokens: int, temperature: float) -> str:
    from transformers import TextIteratorStreamer

    from . import modeling
    messages = fit_context(model, tokenizer, messages, max_tokens)
    encoded = tokenizer(modeling.render(tokenizer, messages), add_special_tokens=False,
                        return_tensors="pt").to(modeling.device())
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    choice = ({"do_sample": True, "temperature": temperature, "top_p": 0.95, "top_k": 50}
              if temperature > 0 else {"do_sample": False})
    thread = threading.Thread(target=model.generate, daemon=True, kwargs={
        "input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"],
        "streamer": streamer, "max_new_tokens": max_tokens,
        "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id, **choice})
    thread.start()
    text = ""
    for piece in streamer:
        print(piece, end="", flush=True)
        text += piece
    thread.join()
    print()
    return text.strip()


def fit_context(model, tokenizer, messages: list[dict], max_tokens: int) -> list[dict]:
    """Drop the oldest turns, never the system message, until the reply has room."""
    from . import modeling
    limit = getattr(model.config, "max_position_embeddings", None) or 8192
    kept = list(messages)
    while len(kept) > 3 and len(tokenizer(modeling.render(tokenizer, kept))["input_ids"]) \
            + max_tokens > limit:
        del kept[1:3]           # a question and its answer
    return kept


def run_code(code: str) -> None:
    """Show the code and run it only after a clear yes. It runs with the user's own rights."""
    print("-" * 60 + f"\n{code}\n" + "-" * 60)
    if input("Bu kod bilgisayarında çalışacak. Onaylıyor musun? (e/h) ").strip().lower() != "e":
        return
    with tempfile.TemporaryDirectory() as folder:
        try:
            subprocess.run([sys.executable, "-I", "-c", code], cwd=folder, timeout=60,
                           env={"PATH": os.environ.get("PATH", ""), "LANG": "en_US.UTF-8"})
        except subprocess.TimeoutExpired:
            print("60 saniyede bitmedi, durduruldu.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", default="configs/smoke.json")
    parser.add_argument("--model", help="a model folder, instead of the project's champion")
    parser.add_argument("--ask", help="answer one question and leave")
    parser.add_argument("--max-tokens", type=int, default=800)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--pairs", default="data/human_pairs.jsonl")
    args = parser.parse_args()

    from . import modeling
    path = args.model or champion(args.project)
    tokenizer, model = modeling.load_tokenizer(path), modeling.load_model(path).eval()
    fresh = [{"role": "system", "content": SYSTEM}]
    if args.ask:
        stream(model, tokenizer, [*fresh, {"role": "user", "content": args.ask}],
               args.max_tokens, args.temperature)
        return

    print(f"Strabon hazır ({path}). /yeni /calistir /sec /cik")
    messages, last = list(fresh), ""
    while True:
        try:
            text = input("\nsen> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/cik":
            break
        if text == "/yeni":
            messages, last = list(fresh), ""
        elif text == "/calistir":
            blocks = code_blocks(last)
            run_code(blocks[-1]) if blocks else print("Son cevapta kod yok.")
        elif text == "/sec":
            if messages[-1]["role"] != "assistant":
                print("Önce bir soru sor.")
                continue
            print("\n[2] ikinci cevap:")
            other = stream(model, tokenizer, messages[:-1], args.max_tokens, 1.0)
            pick = input("Hangisi daha iyi? 1 önceki, 2 yeni, boş kararsız: ").strip()
            if pick in ("1", "2") and other and other != last:
                good, bad = (last, other) if pick == "1" else (other, last)
                Path(args.pairs).parent.mkdir(parents=True, exist_ok=True)
                with Writer(args.pairs) as out:
                    key = record_id(json.dumps(messages[:-1]) + good + bad)
                    if key not in out.ids:
                        out.add({"id": key, "messages": messages[:-1], "chosen": good,
                                 "rejected": bad, "source": "human"})
                last = good
                messages[-1] = {"role": "assistant", "content": good}
                print("Tercihin kaydedildi.")
        elif text.startswith("/"):
            print("Komutlar: /yeni /calistir /sec /cik")
        else:
            messages.append({"role": "user", "content": text})
            print("strabon> ", end="")
            last = stream(model, tokenizer, messages, args.max_tokens, args.temperature)
            messages.append({"role": "assistant", "content": last})


if __name__ == "__main__":
    main()
