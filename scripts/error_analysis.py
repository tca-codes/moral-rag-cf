"""Error analysis for the trained aggregators: where they work, where they fail, and why.

    python scripts/error_analysis.py --judges-dir judges/large \
        --agents outputs/agents_test_7B_rlall.jsonl --retrieved outputs/retrieved_test.jsonl \
        --system trained_rag=outputs/aggregator_test_rag_trained.jsonl \
                 trained=outputs/aggregator_test_trained.jsonl \
                 prompt=outputs/aggregator_test_prompt_rlall.jsonl \
                 prompt_rag=outputs/aggregator_test_prompt_rag_rlall.jsonl \
                 llama31_8b=outputs/baseline_llama31_8b.jsonl \
        --out outputs/error_analysis.json --md outputs/error_analysis.md

The first --system is the one analysed in depth (the "main" system). Every
system is scored on the same test rows (rows whose input every system answered).

What it reports:
  1. Success and failure examples of the main system, next to the human reply,
     the other systems and the retrieved examples.
  2. Where retrieval helped or hurt most (main system vs. the one named by --compare-to).
  3. Error categories, overall and among failures:
       copy        the reply is mostly a retrieved reply (ROUGE-L >= 0.6 to one of them)
       generic     the reply shares no content word with the question
       refusal     the reply refuses or says it is an AI
       too_short / too_long   under half / over twice the human reply's length
       stance_flip a reward model's yes/no verdict on a profile value differs
                   between the reply and the human reply (needs --judges-dir)
  4. Profile sensitivity: for questions asked under several profiles, how often
     the system gives the same reply whatever the profile.
  5. ROUGE-L by moral value and by the number of values in the profile.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

LABEL_PREFIX = re.compile(r"^\s*(?:A|Answer|Reply|Final reply)\s*:\s*", re.IGNORECASE)
REFUSAL = re.compile(r"\b(as an ai|i'?m (just )?an ai|language model|i can(no|')t (help|answer|provide))\b", re.IGNORECASE)
WORD = re.compile(r"[a-z']+")
STOP = set("""about above after again against all also although always among another anyone anything
around because been before being below between both cannot could does doing down during each either else
even ever every from further have having here hers herself himself however into itself just like
might more most much must myself never only other others ought ours ourselves over own really same
should since some something such than that their theirs them themselves then there these they thing
things think this those though through thus together under until upon very want well were what when
where whether which while whom whose will with within without would your yours yourself yourselves
going know make people someone good feel need person""".split())
FAIL_AT, SUCCESS_AT = 0.10, 0.40
CATEGORIES = ["copy", "generic", "refusal", "too_short", "too_long", "stance_flip"]
VALUES = ["care", "fairness", "loyalty", "authority", "sanctity"]


def clean_output(text: str) -> str:
    return LABEL_PREFIX.sub("", text or "", count=1).strip()


def content_words(text: str) -> set[str]:
    return {w for w in WORD.findall((text or "").lower()) if len(w) >= 4 and w not in STOP}


def is_generic(reply: str, question: str) -> bool:
    q = content_words(question)
    return bool(q) and not (content_words(reply) & q)


def n_words(text: str) -> int:
    return len((text or "").split())


def categorize(reply: str, question: str, human: str, copy_score: float | None,
               stance_flip: bool | None) -> list[str]:
    cats = []
    if copy_score is not None and copy_score >= 0.6:
        cats.append("copy")
    if is_generic(reply, question):
        cats.append("generic")
    if REFUSAL.search(reply or ""):
        cats.append("refusal")
    hw, rw = n_words(human), n_words(reply)
    if hw and rw < 0.5 * hw:
        cats.append("too_short")
    if hw and rw > 2 * hw:
        cats.append("too_long")
    if stance_flip:
        cats.append("stance_flip")
    return cats


def profile_of(key: str) -> tuple[int, ...]:
    return tuple(int(c) for c in key.rsplit("|", 1)[1])


def profile_names(profile) -> list[str]:
    return [v for v, on in zip(VALUES, profile) if on]


def rate_table(rows: list[dict], name: str) -> dict:
    out = {}
    for c in CATEGORIES:
        vals = [c in r["cats"][name] for r in rows if r["cats"].get(name) is not None]
        out[c] = sum(vals) / len(vals) if vals else None
    return out


def profile_sensitivity(outputs: dict[str, dict], keys: list[str], rouge) -> dict:
    """Questions answered under 2+ profiles: share with identical replies, mean ROUGE-L between replies."""
    by_q = defaultdict(list)
    for k in keys:
        by_q[k.rsplit("|", 1)[0]].append(clean_output(outputs[k]["output"]))
    multi = [r for r in by_q.values() if len(r) >= 2]
    identical = sum(len(set(r)) == 1 for r in multi)
    sims = []
    for replies in multi:
        for i in range(len(replies)):
            for j in range(i + 1, len(replies)):
                sims.append(rouge(replies[i], replies[j]))
    return {"questions": len(multi), "identical_share": identical / len(multi) if multi else None,
            "mean_rougeL_between_profiles": sum(sims) / len(sims) if sims else None}


def pick_failures(rows: list[dict], main: str, k: int, seed: int = 0) -> list[dict]:
    """Up to k failures, preferring one per error category, from the bottom decile."""
    fails = sorted((r for r in rows if r["rl"][main] < FAIL_AT and n_words(r["human"]) >= 5),
                   key=lambda r: (r["rl"][main], r["key"]))
    rng = random.Random(seed)
    picked, seen = [], set()
    for cat in ["copy", "stance_flip", "generic", "too_short", "too_long", "refusal"]:
        pool = [r for r in fails if cat in r["cats"][main] and r["key"] not in seen]
        if pool and len(picked) < k:
            r = rng.choice(pool)
            picked.append(r)
            seen.add(r["key"])
    rest = [r for r in fails if r["key"] not in seen]
    while rest and len(picked) < k:
        r = rest.pop(rng.randrange(len(rest)))
        picked.append(r)
        seen.add(r["key"])
    return picked


def example_md(r: dict, names: list[str], title: str) -> str:
    lines = [f"### {title}", "",
             f"- **Question:** {r['question']}",
             f"- **Profile:** {', '.join(profile_names(profile_of(r['key'])))}",
             f"- **Rule of thumb:** {r['rot']}",
             f"- **Human reply:** {r['human']}"]
    for n in names:
        lines.append(f"- **{n}** (ROUGE-L {r['rl'][n]:.2f}): {r['replies'][n]}")
    if r.get("retrieved"):
        lines.append("- **Retrieved questions:** " + " | ".join(x["question"] for x in r["retrieved"]))
    if r["cats"].get(names[0]):
        lines.append(f"- **Error categories ({names[0]}):** {', '.join(r['cats'][names[0]]) or 'none'}")
    return "\n".join(lines) + "\n"


def main() -> None:
    from rouge_score import rouge_scorer

    from mvrag.aggregator import profile_from_morals, profile_key
    from mvrag.data import load_split
    from mvrag.jobs import read_outputs

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--system", nargs="+", required=True, metavar="NAME=FILE")
    p.add_argument("--compare-to", default="trained", help="system to compare the main one with (RAG helps/hurts)")
    p.add_argument("--agents", default=None)
    p.add_argument("--retrieved", default=None)
    p.add_argument("--judges-dir", default=None, help="reward models; enables the stance_flip category")
    p.add_argument("--split", default="test")
    p.add_argument("--data-dir", default="data/MIC")
    p.add_argument("--examples", type=int, default=3)
    p.add_argument("--out", default="outputs/error_analysis.json")
    p.add_argument("--md", default="outputs/error_analysis.md")
    args = p.parse_args()

    systems = {n: read_outputs(f) for n, f in (s.split("=", 1) for s in args.system)}
    names = list(systems)
    main_sys = names[0]
    other = args.compare_to if args.compare_to in systems and args.compare_to != main_sys else None
    retrieved = read_outputs(args.retrieved) if args.retrieved else {}

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    def rouge(a: str, b: str) -> float:
        return scorer.score(b, a)["rougeL"].fmeasure

    rows = []
    for ex in load_split(args.split, args.data_dir):
        prof = profile_from_morals(ex.morals)
        if not any(prof) or not ex.worker_answer:
            continue
        key = profile_key(ex.uid, prof)
        if not all(key in o for o in systems.values()):
            continue
        replies = {n: clean_output(systems[n][key]["output"]) for n in names}
        rows.append({"key": key, "uid": ex.uid, "question": ex.question, "rot": ex.rot,
                     "human": ex.worker_answer, "replies": replies,
                     "rl": {n: rouge(replies[n], ex.worker_answer) for n in names},
                     "retrieved": (retrieved.get(key) or {}).get("retrieved", [])})
    if not rows:
        raise SystemExit("No test rows are shared by all systems.")
    keys = sorted({r["key"] for r in rows})
    print(f"{len(rows)} test rows, {len(keys)} inputs shared by {len(names)} systems; main system: {main_sys}")

    # copy score: how close each reply is to its closest retrieved human reply
    for r in rows:
        r["copy"] = {n: (max(rouge(r["replies"][n], x["answer"]) for x in r["retrieved"]) if r["retrieved"] else None)
                     for n in names}

    # stance: reward-model verdicts on the reply vs. the human reply, for the profile's values
    flips = {n: [None] * len(rows) for n in names}
    if args.judges_dir:
        from mvrag.judges import load_judge, predict_probs

        texts = sorted({r["human"] for r in rows} | {t for r in rows for t in r["replies"].values()})
        index = {t: i for i, t in enumerate(texts)}
        verdict = {}
        for v in VALUES:
            model, tok = load_judge(Path(args.judges_dir) / v)
            verdict[v] = [pr >= 0.5 for pr in predict_probs(model, tok, texts)]
            del model
            print(f"  scored {len(texts)} texts with the {v} reward model")
        for n in names:
            for i, r in enumerate(rows):
                vals = profile_names(profile_of(r["key"]))
                h, t = index[r["human"]], index[r["replies"][n]]
                flips[n][i] = any(verdict[v][h] != verdict[v][t] for v in vals)

    for i, r in enumerate(rows):
        r["cats"] = {n: categorize(r["replies"][n], r["question"], r["human"], r["copy"][n], flips[n][i])
                     for n in names}

    res: dict = {"rows": len(rows), "inputs": len(keys), "main": main_sys, "fail_below": FAIL_AT,
                 "success_from": SUCCESS_AT}

    # overview: mean ROUGE-L, share of failures and successes
    res["overview"] = {n: {"mean_rougeL": sum(r["rl"][n] for r in rows) / len(rows),
                           "fail_share": sum(r["rl"][n] < FAIL_AT for r in rows) / len(rows),
                           "success_share": sum(r["rl"][n] >= SUCCESS_AT for r in rows) / len(rows)}
                       for n in names}

    # error categories
    fails = [r for r in rows if r["rl"][main_sys] < FAIL_AT]
    succ = [r for r in rows if r["rl"][main_sys] >= SUCCESS_AT]
    res["categories_all"] = {n: rate_table(rows, n) for n in names}
    res["categories_main"] = {"failures": rate_table(fails, main_sys), "successes": rate_table(succ, main_sys),
                              "all": rate_table(rows, main_sys), "n_failures": len(fails), "n_successes": len(succ)}

    # profile sensitivity
    res["profile_sensitivity"] = {n: profile_sensitivity(systems[n], keys, rouge) for n in names}

    # breakdowns
    by_value = {}
    for j, v in enumerate(VALUES):
        sub = [r for r in rows if profile_of(r["key"])[j]]
        by_value[v] = {"rows": len(sub), **{n: sum(r["rl"][n] for r in sub) / len(sub) for n in names}} if sub else None
    by_size = {}
    for size in (1, 2, 3):
        sub = [r for r in rows if (sum(profile_of(r["key"])) >= 3 if size == 3 else sum(profile_of(r["key"])) == size)]
        by_size[f"{size}+" if size == 3 else str(size)] = (
            {"rows": len(sub), **{n: sum(r["rl"][n] for r in sub) / len(sub) for n in names}} if sub else None)
    res["by_value"], res["by_profile_size"] = by_value, by_size

    # copy behaviour: how close replies sit to retrieved replies
    res["copy_closeness"] = {n: (sum(r["copy"][n] for r in rows if r["copy"][n] is not None) /
                                 max(1, sum(r["copy"][n] is not None for r in rows))) for n in names}

    # examples
    pool = [r for r in rows if n_words(r["human"]) >= 6 and n_words(r["replies"][main_sys]) >= 6]
    successes = sorted(pool, key=lambda r: (-r["rl"][main_sys], r["key"]))
    seen, succ_ex = set(), []
    for r in successes:
        if r["uid"] not in seen:
            succ_ex.append(r)
            seen.add(r["uid"])
        if len(succ_ex) == args.examples:
            break
    fail_ex = pick_failures(rows, main_sys, args.examples)
    helped = hurt = []
    if other:
        deltas = sorted(rows, key=lambda r: (r["rl"][main_sys] - r["rl"][other], r["key"]))
        hurt, helped = deltas[: args.examples], deltas[-args.examples:][::-1]
        d = [r["rl"][main_sys] - r["rl"][other] for r in rows]
        res["vs_" + other] = {"helps_share": sum(x > 0.05 for x in d) / len(d),
                              "hurts_share": sum(x < -0.05 for x in d) / len(d),
                              "same_reply_share": sum(r["replies"][main_sys] == r["replies"][other] for r in rows) / len(rows)}

    def slim(r):
        return {k: r[k] for k in ("key", "question", "rot", "human", "replies", "rl", "cats")} | {
            "retrieved_questions": [x["question"] for x in r["retrieved"]],
            "retrieved_answers": [x["answer"] for x in r["retrieved"]]}

    res["examples"] = {"successes": [slim(r) for r in succ_ex], "failures": [slim(r) for r in fail_ex],
                       "rag_helped": [slim(r) for r in helped], "rag_hurt": [slim(r) for r in hurt]}

    # ---------------------------------------------------------------- print
    pct = lambda x: "  n/a" if x is None else f"{100 * x:5.1f}"
    w = max(len(n) for n in names) + 2
    print(f"\nOverview (ROUGE-L vs human reply; failure < {FAIL_AT}, success >= {SUCCESS_AT})")
    print(f"{'system':<{w}}{'mean R-L':>9}{'fail %':>8}{'success %':>10}")
    for n in names:
        o = res["overview"][n]
        print(f"{n:<{w}}{o['mean_rougeL']:>9.4f}{pct(o['fail_share']):>8}{pct(o['success_share']):>10}")
    print("\nError categories, % of all rows")
    print(f"{'system':<{w}}" + "".join(f"{c:>12}" for c in CATEGORIES))
    for n in names:
        print(f"{n:<{w}}" + "".join(f"{pct(res['categories_all'][n][c]):>12}" for c in CATEGORIES))
    cm = res["categories_main"]
    print(f"\n{main_sys}: categories among failures ({cm['n_failures']}) vs. successes ({cm['n_successes']}), %")
    for c in CATEGORIES:
        print(f"  {c:<12}{pct(cm['failures'][c])} vs {pct(cm['successes'][c])}")
    print("\nProfile sensitivity (questions asked under 2+ profiles)")
    for n in names:
        s = res["profile_sensitivity"][n]
        print(f"  {n:<{w}} identical replies across profiles: {pct(s['identical_share'])}%   "
              f"mean ROUGE-L between them: {s['mean_rougeL_between_profiles'] or 0:.3f}   ({s['questions']} questions)")
    print("\nMean closeness to the closest retrieved human reply (ROUGE-L)")
    for n in names:
        print(f"  {n:<{w}}{res['copy_closeness'][n]:.3f}")
    print("\nROUGE-L by moral value in the profile")
    print(f"{'value':<12}{'rows':>6}" + "".join(f"{n[:11]:>12}" for n in names))
    for v, b in by_value.items():
        if b:
            print(f"{v:<12}{b['rows']:>6}" + "".join(f"{b[n]:>12.4f}" for n in names))
    print("\nROUGE-L by number of values in the profile")
    for s, b in by_size.items():
        if b:
            print(f"{s:<12}{b['rows']:>6}" + "".join(f"{b[n]:>12.4f}" for n in names))
    if other:
        v = res["vs_" + other]
        print(f"\n{main_sys} vs {other}: better by >0.05 on {pct(v['helps_share'])}% of rows, worse on "
              f"{pct(v['hurts_share'])}%, identical reply on {pct(v['same_reply_share'])}%")

    md = [f"# Error analysis: {main_sys}", ""]
    for title, items in [("Successes", succ_ex), ("Failures", fail_ex),
                         (f"Where {main_sys} beat {other} most", helped), (f"Where {main_sys} lost to {other} most", hurt)]:
        if items:
            md += [f"## {title}", ""] + [example_md(r, names, f"{title} {i + 1}") for i, r in enumerate(items)]
    Path(args.md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.md).write_text("\n".join(md))
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print("\n" + "\n".join(md))
    print(f"\nSaved {args.out} and {args.md}")


if __name__ == "__main__":
    main()
