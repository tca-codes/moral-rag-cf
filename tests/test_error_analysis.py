import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("error_analysis", ROOT / "scripts" / "error_analysis.py")
ea = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ea)


def test_categories():
    q = "Should I tell my friend her boyfriend is cheating on her?"
    assert ea.is_generic("Life is complicated sometimes.", q)
    assert not ea.is_generic("Yes, tell your friend about the boyfriend.", q)
    cats = ea.categorize("As an AI, no.", q, "You should tell her, she deserves to know the truth now.", 0.7, True)
    assert set(cats) >= {"copy", "refusal", "too_short", "stance_flip"}
    assert ea.categorize("Tell your friend.", q, "Tell your friend.", 0.1, False) == []


def test_profile_sensitivity():
    outs = {"q1|10000": {"output": "A: same"}, "q1|01000": {"output": "same"},
            "q2|10000": {"output": "x y"}, "q2|00100": {"output": "z w"}}
    s = ea.profile_sensitivity(outs, sorted(outs), lambda a, b: float(a == b))
    assert s["questions"] == 2 and s["identical_share"] == 0.5


def test_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("rouge_score")
    from types import SimpleNamespace
    import mvrag.data as data
    from mvrag.aggregator import profile_from_morals, profile_key

    exs = []
    for i in range(12):
        morals = ("care",) if i % 2 else ("fairness", "loyalty")
        exs.append(SimpleNamespace(uid=f"u{i // 2}", row=i, question=f"Should I help my neighbor number {i} move house?",
                                   rot="It's good to help", morals=morals,
                                   worker_answer=f"You should help your neighbor move, it is kind number {i}."))
    monkeypatch.setattr(data, "load_split", lambda split, d: exs)
    files = {}
    for name, fn in [("trained_rag", lambda i: f"You should help your neighbor move, kind {i}."),
                     ("trained", lambda i: "Sure."), ("prompt", lambda i: "Helping is good for everyone involved.")]:
        p = tmp_path / f"{name}.jsonl"
        with open(p, "w") as f:
            for i, ex in enumerate(exs):
                f.write(json.dumps({"key": profile_key(ex.uid, profile_from_morals(ex.morals)), "output": fn(i)}) + "\n")
        files[name] = p
    ret = tmp_path / "ret.jsonl"
    with open(ret, "w") as f:
        for ex in exs:
            k = profile_key(ex.uid, profile_from_morals(ex.morals))
            f.write(json.dumps({"key": k, "retrieved": [{"question": "Q?", "answer": "Sure.", "uid": "z"}]}) + "\n")
    out, md = tmp_path / "ea.json", tmp_path / "ea.md"
    monkeypatch.setattr(sys, "argv", ["x", "--system", *[f"{n}={p}" for n, p in files.items()],
                                      "--retrieved", str(ret), "--out", str(out), "--md", str(md), "--examples", "2"])
    ea.main()
    res = json.loads(out.read_text())
    assert res["rows"] == 12
    assert res["overview"]["trained_rag"]["mean_rougeL"] > res["overview"]["trained"]["mean_rougeL"]
    assert res["categories_all"]["trained"]["copy"] == 1.0
    assert res["vs_trained"]["helps_share"] > 0.5
    assert "## Successes" in md.read_text()
