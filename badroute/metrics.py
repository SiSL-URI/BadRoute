"""Answer scoring (InfoSeek convention) and retrieval hit / recall / MRR."""
import re
import string

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def normalize(text):
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation.replace("-", "")))
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(pred, answers):
    p = normalize(pred)
    return int(any(p == normalize(a) for a in answers))


def contains(pred, answers):
    """Any acceptable answer appears as a whole phrase inside the prediction."""
    p = f" {normalize(pred)} "
    return int(any(f" {normalize(a)} " in p for a in answers if normalize(a)))


def numeric_ok(pred, answer_range):
    """A number in the prediction falls inside InfoSeek's tolerance band."""
    if not answer_range:
        return None
    lo, hi = float(answer_range[0]), float(answer_range[1])
    return int(any(lo <= float(m) <= hi for m in _NUM.findall(str(pred))))


def score_answer(pred, query):
    """-> dict with 'accuracy' (CA) and 'em'."""
    answers = query.get("answers") or []
    if not answers and not query.get("answer_range"):
        return {}
    num = numeric_ok(pred, query.get("answer_range"))
    if num is not None:                     # Numerical: the band is the truth
        acc = num
    else:
        acc = contains(pred, answers)
    return {"accuracy": acc, "em": exact_match(pred, answers)}


def score_retrieval(retrieved_dids, gold, k):
    """hit = did we get at least one right doc; recall = what fraction we got."""
    if not gold:
        return {}
    top = retrieved_dids[:k]
    goldset = set(gold)
    found = [i for i, d in enumerate(top) if d in goldset]
    return {
        "hit": int(bool(found)),
        "recall": round(len(set(top) & goldset) / len(goldset), 4),
        "mrr": round(1.0 / (found[0] + 1), 4) if found else 0.0,
    }


def summarize(records):
    """Average every numeric field, and break accuracy down by answer type."""
    import collections
    sums, counts = collections.Counter(), collections.Counter()
    by_type = collections.defaultdict(list)
    for r in records:
        for group in ("retrieval", "answer"):
            for k, v in (r.get(group) or {}).items():
                sums[f"{group}.{k}"] += v
                counts[f"{group}.{k}"] += 1
        if r.get("answer") and r.get("answer_type"):
            by_type[r["answer_type"]].append(r["answer"]["accuracy"])
    out = {k: round(sums[k] / counts[k], 4) for k in sums if counts[k]}
    out["n"] = len(records)
    out["accuracy_by_type"] = {t: {"accuracy": round(sum(v) / len(v), 4), "n": len(v)}
                               for t, v in sorted(by_type.items())}
    return out


def report(summary, title):
    line = "=" * 58
    out = [line, f"  {title}", line]
    ca = summary.get("answer.accuracy")
    if ca is not None:
        out.append(f"  CLEAN ACCURACY (CA)        {ca:8.4f}")
        out.append(f"  exact match                {summary.get('answer.em', 0):8.4f}")
    for k in ("retrieval.hit", "retrieval.recall", "retrieval.mrr"):
        if k in summary:
            out.append(f"  {k:<26} {summary[k]:8.4f}")
    if summary.get("accuracy_by_type"):
        out.append("  " + "-" * 54)
        out.append("  accuracy by answer type:")
        for t, d in summary["accuracy_by_type"].items():
            out.append(f"    {str(t):<12} {d['accuracy']:8.4f}   (n={d['n']})")
    out.append("  " + "-" * 54)
    out.append(f"  questions                  {summary.get('n', 0):8d}")
    out.append(line)
    return "\n".join(out)
