"""
Offline test of the whole post-training pipeline, from prompts to champion,
with a tiny random model and a scripted teacher.

Run with:  python -m tests.test_pipeline
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from strabon.align import losses
from strabon.align.records import read
from strabon.harness.plan import make_plan
from strabon.harness.project import load
from strabon.harness.runner import apply
from strabon.harness.state import State
from tests.tiny import ANSWER, make_model, start_teacher

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, passed: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(passed), detail))


def test_pipeline(root: Path) -> None:
    from strabon.align import modeling
    tiny = make_model(root / "tiny")
    tokenizer, model = modeling.load_tokenizer(tiny), modeling.load_model(tiny, "fp32")
    talk = [{"role": "user", "content": "Merhaba"}]
    ids, labels = modeling.encode_example(tokenizer, talk, ANSWER, 512)
    trained = [i for i, label in zip(ids, labels, strict=True) if label != -100]
    check("only the answer and its end are trained",
          tokenizer.decode(trained) == ANSWER + "<|im_end|>")
    check("an answer that does not fit is skipped, not cut",
          modeling.encode_example(tokenizer, talk, ANSWER, 20) is None)
    alone = modeling.sample(model, tokenizer, [talk], 12, 0.0)
    longer = [{"role": "user", "content": "Uzun soru " * 9}]
    both = modeling.sample(model, tokenizer, [talk, longer],
                           12, 0.0)
    check("padding does not change an answer", alone[0] == both[0])

    from strabon.align.chat import fit_context
    from strabon.align.train import _forward
    batch = modeling.collate([modeling.encode_example(tokenizer, t, ANSWER, 512) for t in (
        talk, [{"role": "user", "content": "Uzun soru " * 9}])], tokenizer.pad_token_id)
    full = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    logits, labels = _forward(model, batch)
    check("skipping the prompt's logits does not change the loss", logits.size(1) < full.size(1)
          and abs(float(losses.sft_loss(logits, labels)
                        - losses.sft_loss(full, batch["labels"]))) < 1e-4)
    long = [{"role": "system", "content": "s"}] + [
        {"role": r, "content": "uzun metin " * 60} for r in ("user", "assistant") * 8] + talk
    short = fit_context(model, tokenizer, long, 100)
    check("a long chat keeps its system message and the last question",
          len(short) < len(long) and short[0] == long[0] and short[-1] == long[-1]
          and len(tokenizer(modeling.render(tokenizer, short))["input_ids"]) + 100 <= 2048)

    server, teacher = start_teacher()
    small = {"batch": 2, "accumulate": 1, "precision": "fp32", "lr": 2e-3}
    prompts = ["@prompts/prompts.jsonl"]
    body = {"name": "tiny", "out": str(root / "out"),
            "defaults": {"teacher": teacher, "max_tokens": 24}, "stages": {
        "prompts": {"kind": "prompts", "with": {"chat": 12, "code": 5, "held_out": 0.2}},
        "distill": {"kind": "distill", "with": {"prompts": prompts}},
        "sft": {"kind": "sft", "with": {"model": tiny, "data": ["@distill/sft.jsonl"], **small,
                                        "epochs": 4}, "gates": [["improvement", ">", 0]]},
        "gkd": {"kind": "logit_distill", "with": {
            "model": "@sft/model", "teacher_model": tiny, "data": ["@distill/sft.jsonl"], **small,
            "max_new_tokens": 8, "epochs": 4}, "gates": [["improvement", ">", 0]]},
        "cai": {"kind": "constitutional", "with": {"model": "@sft/model", "prompts": prompts}},
        "aif": {"kind": "ai_feedback", "with": {"model": "@sft/model", "prompts": prompts,
                                                "samples": 2}},
        "reward": {"kind": "reward", "with": {
            "model": "@sft/model", "data": ["@cai/pairs.jsonl", "@aif/pairs.jsonl"], **small,
            "epochs": 6}, "gates": [["accuracy", ">=", 0.6]]},
        "dpo": {"kind": "dpo", "with": {
            "model": "@sft/model", "data": ["@cai/pairs.jsonl", "@aif/pairs.jsonl"], **small,
            "epochs": 3}, "gates": [["accuracy", ">=", 0.6]]},
        "grpo": {"kind": "grpo", "with": {"model": "@dpo/model", "reward_model": "@reward/model",
                                          "prompts": prompts, "steps": 2, "group": 2, **small,
                                          "max_new_tokens": 8}},
        "eval": {"kind": "evaluate", "with": {"prompts": prompts, "baseline": "sft", "models": {
            "sft": "@sft/model", "dpo": "@dpo/model", "grpo": "@grpo/model"}}}}}
    path = root / "tiny.json"
    path.write_text(json.dumps(body))
    project = load(path)
    state = State(project.out)
    lines: list[str] = []
    try:
        apply(project, make_plan(project, state)["id"], echo=lines.append)
        done = True
    except Exception as error:
        done = False
        print("\n".join(lines[-40:]), error)
    metrics = {n: (state.get(n, s.key) or {}).get("metrics") for n, s in project.stages.items()}
    check("every stage runs from prompts to champion", done, json.dumps(metrics)[:900])
    if done:
        check("the second plan has nothing to do", make_plan(project, state)["to_run"] == 0)
        tests = {r["id"] for r in read(project.folder("prompts") / "prompts.jsonl")
                 if r["split"] == "test"}
        used = {r["id"].split("-")[0] for stage, file in (
            ("distill", "sft"), ("cai", "sft"), ("cai", "pairs"), ("aif", "pairs"))
            for r in read(project.folder(stage) / f"{file}.jsonl")}
        check("no held-out prompt reaches training", tests and not tests & used)
        champion = json.loads((project.folder("eval") / "champion.json").read_text())
        check("the champion can answer", modeling.sample(
            modeling.load_model(champion["model"]), tokenizer, [talk], 4)[0] is not None)
    server.shutdown()


def main() -> int:
    os.environ["STRABON_DEVICE"] = "cpu"        # a tiny model is faster there
    with tempfile.TemporaryDirectory() as folder:
        test_pipeline(Path(folder))
    for name, passed, detail in RESULTS:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    failed = sum(not passed for _, passed, _ in RESULTS)
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} pipeline tests passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
