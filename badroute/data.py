"""Read M-BEIR InfoSeek / OVEN into plain dictionaries."""
import json
import os

import config


def _read_jsonl(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_pool(dataset, task=8, limit=None):
    """The knowledge base: every candidate document."""
    path = config.pool_file(dataset, task)
    docs = []
    for r in _read_jsonl(path):
        docs.append({
            "did": str(r["did"]),
            "text": r.get("txt", "") or "",
            "image": os.path.join(config.MBEIR, r["img_path"]) if r.get("img_path") else None,
        })
        if limit and len(docs) >= limit:
            break
    return docs


def _clean_answers(answer_eval, answer):
    """InfoSeek stores numeric answers as "{'wikidata': 78.0, 'range': [70.2, 85.8]}".

    Split that into a plain answer string plus the tolerance band, so a model saying
    "78 km" can be scored. String/Time answers pass through untouched.
    """
    import ast

    raw = answer_eval or answer or []
    if isinstance(raw, str):
        raw = [raw]
    out, rng = [], None
    for a in raw:
        a = str(a)
        if a.startswith("{") and "wikidata" in a:
            try:
                d = ast.literal_eval(a)
                v = d.get("wikidata")
                if v is not None:
                    out.append(str(int(v)) if float(v).is_integer() else str(v))
                if d.get("range"):
                    rng = [float(x) for x in d["range"]]
                continue
            except (ValueError, SyntaxError):
                pass
        out.append(a)
    seen, uniq = set(), []
    for a in out:
        if a not in seen:
            seen.add(a)
            uniq.append(a)
    return uniq, rng


_TITLE_CACHE = {}


def entity_titles(dataset, task=8):
    """did -> wikipedia_title for a candidate pool (cached).

    Used to give OVEN its answers: the gold entity's title is the answer to questions
    like 'What is the name of this place?'. Reading the 335k-doc pool takes ~15s the
    first time, then it's cached for the rest of the process.
    """
    key = (dataset, task)
    if key not in _TITLE_CACHE:
        m = {}
        for r in _read_jsonl(config.pool_file(dataset, task)):
            src = r.get("src_content")
            src = json.loads(src) if isinstance(src, str) else (src or {})
            title = src.get("wikipedia_title")
            if title:
                m[str(r["did"])] = title
        _TITLE_CACHE[key] = m
    return _TITLE_CACHE[key]


def load_queries(dataset, task=8, split="test", limit=None, pool_dids=None):
    """The questions. Each is an image plus a text question about that image.

    pool_dids: if given, gold ids are filtered to documents that are actually in the
    index. A query's gold list spans M-BEIR sources ("6:" = InfoSeek pages, "5:" =
    OVEN pages) but each pool holds only one source, so unfiltered gold would count a
    miss for a document that was never indexed.
    """
    path = config.query_file(dataset, task, split)
    titles = None                        # lazy: only OVEN needs the gold-title lookup
    queries = []
    for r in _read_jsonl(path):
        src = r.get("query_src_content")
        src = json.loads(src) if isinstance(src, str) else (src or {})
        answers, rng = _clean_answers(src.get("answer_eval"), src.get("answer"))
        answer_type = src.get("question_type")            # String / Numerical / Time
        gold = [str(d) for d in r.get("pos_cand_list", [])]
        if pool_dids is not None:
            gold = [d for d in gold if d in pool_dids]

        # OVEN task8 carries no answer string -- the ground truth is the entity's wiki
        # page. Its answer IS the entity name, so derive it from the gold doc's title.
        # This makes OVEN a normal question-answering set the targeted attack can use.
        if not answers:
            if titles is None:
                titles = entity_titles(dataset, task)     # did -> wikipedia_title (cached)
            for g in gold:
                if g in titles:
                    answers = [titles[g]]
                    answer_type = answer_type or "String"
                    break

        queries.append({
            "qid": str(r["qid"]),
            "question": r.get("query_txt", "") or "",
            "image": os.path.join(config.MBEIR, r["query_img_path"]) if r.get("query_img_path") else None,
            "answers": answers,
            "answer_range": rng,
            "answer_type": answer_type,
            "entity_id": src.get("entity_id"),
            "gold": gold,
        })
        if limit and len(queries) >= limit:
            break
    return queries


def summary(rows, kind):
    n_img = sum(1 for r in rows if r.get("image"))
    if kind == "pool":
        return f"{len(rows)} documents ({n_img} with an image)"
    n_ans = sum(1 for r in rows if r.get("answers"))
    n_gold = sum(1 for r in rows if r.get("gold"))
    return (f"{len(rows)} questions ({n_img} with an image, "
            f"{n_ans} with answers, {n_gold} with reachable gold docs)")


def load_query_pool(path):
    """Load a curated pool file (from build_clean_pool.py / intersect_pools.py) back
    into the same query-dict shape load_queries produces, so attacks can run on it."""
    out = []
    for r in _read_jsonl(path):
        out.append({
            "qid": r["qid"], "question": r["question"],
            "image": config.resolve_image(r.get("image")),
            "answers": r.get("answers", []), "answer_range": r.get("answer_range"),
            "answer_type": r.get("answer_type"), "gold": r.get("gold", []),
            "entity_id": r.get("entity_id"),
        })
    return out
