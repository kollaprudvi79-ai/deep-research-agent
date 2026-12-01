"""dra ask "question"      research one question
dra search "query"     show ranked passages
dra eval-retrieval     ablation table on the labelled questions
dra eval-answers       answer quality: gold citation rate and support rate"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="dra")
    p.add_argument("--corpus", default=None, help="folder with pep-*.rst files")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask"); a.add_argument("question"); a.add_argument("--llm"); a.add_argument("--final-only", action="store_true")
    s = sub.add_parser("search"); s.add_argument("query"); s.add_argument("-k", type=int, default=5)
    e = sub.add_parser("eval-retrieval"); e.add_argument("--out", default="reports/retrieval_ablation.json")
    w = sub.add_parser("eval-answers"); w.add_argument("--llm"); w.add_argument("--out", default="reports/answer_eval.json")
    args = p.parse_args(argv)

    from .index import DEFAULT_CORPUS, get_retriever
    corpus = args.corpus or DEFAULT_CORPUS

    if args.cmd == "search":
        from .retrieve import HeuristicReranker
        for h in get_retriever(corpus).search(args.query, k=args.k, reranker=HeuristicReranker()):
            print(f"PEP {h.chunk.pep:<5} {h.chunk.title[:50]:<50} | {h.chunk.section[:30]:<30} | {h.chunk.text[:90]}")
    elif args.cmd == "ask":
        from .agent import ResearchAgent
        from .llm import get_llm
        filters = {"status": ["Final", "Accepted", "Active", "Provisional"]} if args.final_only else None
        out = ResearchAgent(get_retriever(corpus), get_llm(args.llm)).run(args.question, filters)
        print(out["answer"], "\n")
        for src in out["sources"]:
            print(f"[{src['n']}] PEP {src['pep']}: {src['title']} / {src['section']}  {src['url']}")
        print(f"\nsupport rate {out['support_rate']:.0%}, dropped {len(out['dropped'])} sentence(s), "
              f"plan {out['plan']}")
    elif args.cmd == "eval-retrieval":
        from .corpus import load_corpus
        from .evals import ablation, load_questions
        from .retrieve import make_embedder
        rows = ablation(load_corpus(corpus), load_questions(), make_embedder)
        print(f"{'config':<44}{'recall@5':>9}{'MRR@10':>9}{'nDCG@10':>9}{'ms/q':>8}")
        for r in rows:
            print(f"{r['config']:<44}{r['recall@5']:>9.3f}{r['mrr@10']:>9.3f}{r['ndcg@10']:>9.3f}{r['ms_per_query']:>8}")
        _save(args.out, rows)
    elif args.cmd == "eval-answers":
        from .agent import ResearchAgent
        from .evals import load_questions
        from .llm import get_llm
        agent = ResearchAgent(get_retriever(corpus), get_llm(args.llm))
        rows = []
        for q in load_questions():
            out = agent.run(q["question"])
            cited = {s["pep"] for s in out["sources"]}
            rows.append({"id": q["id"], "gold_cited": bool(cited & set(q["gold_peps"])),
                         "support_rate": out["support_rate"], "dropped": len(out["dropped"]),
                         "retrieval_passes": sum(t["node"] == "retrieve" for t in out["trace"])})
        summary = {"questions": len(rows),
                   "gold_source_cited": round(float(np.mean([r["gold_cited"] for r in rows])), 4),
                   "mean_support_rate": round(float(np.mean([r["support_rate"] for r in rows])), 4),
                   "answers_with_dropped_claims": sum(r["dropped"] > 0 for r in rows),
                   "second_retrieval_pass": sum(r["retrieval_passes"] > 1 for r in rows)}
        print(json.dumps(summary, indent=2))
        _save(args.out, {"summary": summary, "rows": rows})


def _save(path: str, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str))


if __name__ == "__main__":
    main()
