"""
Measure every candidate on held-out prompts and promote the best one.

Tests score code. A judge compares chat answers with the baseline's, in both
orders. No stage ever trains on these prompts. A later training stage is not
assumed to be better: it is promoted only when the numbers say so.
"""

from __future__ import annotations

import json
import math

from strabon.harness.kinds import Param, kind

from . import quality
from .generate import code_score, compare
from .records import Writer, read
from .teacher import Teacher


def wilson(successes: float, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval of a share. Honest for small samples, unlike mean +- 2 sd."""
    if total == 0:
        return 0.0, 1.0
    share = successes / total
    centre = (share + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(share * (1 - share) / total + z * z / (4 * total ** 2)) \
        / (1 + z * z / total)
    return max(0.0, centre - half), min(1.0, centre + half)


def choose(board: dict[str, dict], baseline: str) -> str:
    """
    The candidate with the best mean of code and chat score.

    One that solves fewer coding tasks than the baseline is out, so a gain in
    pleasing style cannot pay for lost ability. Ties go to the earlier stage.
    """
    floor = board[baseline]["code"]
    best = baseline
    for name, row in board.items():
        if row["code"] >= floor and row["score"] > board[best]["score"] + 1e-9:
            best = name
    return best


@kind("evaluate", "Compare models on held-out prompts, write a scoreboard and name a champion.",
      {"teacher": Param("teacher", help="the judge"), "prompts": Param("data"),
       "models": Param("models", help="name to model, in training order"),
       "baseline": Param("str", help="the name the others are compared with"),
       "constitution": Param("path", "configs/constitution.json"),
       "max_tokens": Param("int", 700)},
      ["scoreboard.json", "champion.json"],
      ["champion_code", "champion_chat", "champion_sound", "gain"], version=2)
def evaluate(ctx) -> dict:
    from . import modeling
    if ctx.p.baseline not in ctx.p.models:
        raise ValueError(f"baseline '{ctx.p.baseline}' is not one of the models")
    tests = [r for r in read(*ctx.p.prompts) if r["split"] == "test"]

    answers: dict[str, dict[str, dict]] = {}
    for name, path in ctx.p.models.items():
        with Writer(ctx.folder / f"answers-{name}.jsonl") as out:
            todo = [t for t in tests if t["id"] not in out.ids]
            if todo:
                print(f"{name}: answering {len(todo)} prompts")
                tokenizer, model = modeling.load_tokenizer(path), modeling.load_model(path)
                for start in range(0, len(todo), 8):
                    chunk = todo[start:start + 8]
                    replies = modeling.sample(model, tokenizer, [t["messages"] for t in chunk],
                                              ctx.p.max_tokens, temperature=0.0)
                    for test, (text, finished) in zip(chunk, replies, strict=True):
                        out.add({"id": test["id"], "text": text, "finished": finished})
                del model
                modeling.free()
            answers[name] = {r["id"]: r for r in out.records}

    code = [t for t in tests if t["kind"] == "code"]
    chat = [t for t in tests if t["kind"] == "chat"]
    board = {}
    with Teacher(ctx.p.teacher, ctx.folder / "teacher.txt") as teacher:
        for name in ctx.p.models:
            mine, base = answers[name], answers[ctx.p.baseline]
            solved = sum(code_score(t, mine[t["id"]]["text"]) == 1.0 for t in code)

            def judge(test, mine=mine, base=base):
                a, b = mine[test["id"]], base[test["id"]]
                good = [r["finished"] and not quality.problem(r["text"], "chat") for r in (a, b)]
                if a["text"] == b["text"] or good == [False, False]:
                    return 0
                if good[0] != good[1]:
                    return 1 if good[0] else -1
                return compare(teacher, test, a["text"], b["text"], ctx.p.constitution)

            votes = [0] * len(chat)
            if name != ctx.p.baseline:
                # Verdicts are kept as they come, so a cut stage does not ask again.
                with Writer(ctx.folder / f"votes-{name}.jsonl") as out:
                    waiting = [t for t in chat if t["id"] not in out.ids]
                    for test, vote in teacher.map(judge, waiting):
                        out.add({"id": test["id"], "vote": vote})
                    votes = [r["vote"] for r in out.records]
            points = sum((v + 1) / 2 for v in votes)       # a tie is half a win
            sound = sum(mine[t["id"]]["finished"] and not quality.problem(
                mine[t["id"]]["text"], t["kind"]) for t in tests)
            row = {"model": ctx.p.models[name], "code": solved / max(1, len(code)),
                   "code_interval": wilson(solved, len(code)),
                   "chat": points / max(1, len(chat)), "chat_interval": wilson(points, len(chat)),
                   "wins": votes.count(1), "losses": votes.count(-1), "ties": votes.count(0),
                   "sound": sound / max(1, len(tests)), "tests": len(tests)}
            row["score"] = (row["code"] + row["chat"]) / 2
            board[name] = row
            print(f"{name}: code {row['code']:.0%} ({solved}/{len(code)}), chat "
                  f"{row['chat']:.0%} against {ctx.p.baseline}, sound {row['sound']:.0%}")

    champion = choose(board, ctx.p.baseline)
    best = board[champion]
    (ctx.folder / "scoreboard.json").write_text(json.dumps(board, indent=2))
    (ctx.folder / "champion.json").write_text(json.dumps(
        {"name": champion, "model": best["model"], "score": best["score"]}, indent=2))
    print(f"champion: {champion}")
    return {"champion_code": best["code"], "champion_chat": best["chat"],
            "champion_sound": best["sound"], "gain": best["score"] - board[ctx.p.baseline]["score"]}
