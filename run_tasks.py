"""Run the DR Tulu 2 research tasks against the local corpus and grade them.

Usage:
    python run_tasks.py --model ../models/allenai_DR-Tulu2-4B-Q4_K_M.gguf
    python run_tasks.py --model <path> --only T1 T3 --out results

Grading is mechanical string matching against the answer key in tasks.json
plus a check that the agent actually read a supporting document. A human
still reviews each transcript before calling an answer correct.
"""

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bm25 import BM25, load_corpus
from tools import LocalTools
from agent import Agent


def norm(s):
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def grade(task, record, docs_by_id):
    ans = norm(record["final_answer"])
    checks = [norm(c) in ans for c in task["check"]]
    must_not_ok = all(norm(m) not in ans for m in task.get("must_not", []))
    # Did the agent browse a supporting document?
    browsed_urls = set()
    for turn in record["turns"]:
        for tr in turn.get("tool_results", []):
            if tr["name"] == "webterminal":
                m = re.search(r"browse\s+(\S+)", tr["arguments"].get("command", ""))
                if m:
                    browsed_urls.add(m.group(1))
    support_urls = {docs_by_id[d]["url"] for d in task["support_docs"] if d in docs_by_id}
    distractor_urls = {docs_by_id[d]["url"] for d in task.get("distractor_docs", []) if d in docs_by_id}
    read_support = bool(browsed_urls & support_urls)
    read_distractor = bool(browsed_urls & distractor_urls)
    verdict = "correct" if all(checks) and must_not_ok else ("partial" if any(checks) else "wrong")
    return {
        "verdict": verdict,
        "checks_passed": sum(checks),
        "checks_total": len(checks),
        "must_not_ok": must_not_ok,
        "read_support_doc": read_support,
        "read_distractor_doc": read_distractor,
        "browsed_urls": sorted(browsed_urls),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", default="corpus.jsonl")
    ap.add_argument("--tasks", default="tasks.json")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-ctx", type=int, default=12288,
                    help="12288: the 8192 default exhausted on long tasks (T1 hit it "
                    "at turn 16); KV cache at 12288 is 1.61 GB, fits the VM")
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--max-tool-calls", type=int, default=25)
    ap.add_argument("--n-threads", type=int, default=2,
                    help="2 is fastest measured on this VM (1: 3.0, 2: 4.2, 4: 2.2 tok/s)")
    ap.add_argument("--max-tokens-per-turn", type=int, default=512,
                    help="cap per turn: the model thinks at length (1024-token turns "
                    "took ~4 min each); 512 fits a focused think + one tool call or "
                    "a full final answer (T1's answer turn hit the 384 cap "
                    "mid-calculation and was truncated)")
    ap.add_argument("--chat-template", default=None,
                    help="defaults to the release's chat_template.jinja next to the work dir")
    args = ap.parse_args()

    from llama_cpp import Llama

    # Use the release's own chat template, not the one embedded in the
    # bartowski GGUF (which is the stock Qwen3.5 multimodal template and
    # does not declare the Hermes <tool_call> interface the model was
    # trained with). Resolved relative to this script's parent dir.
    if args.chat_template is None:
        args.chat_template = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "model-card", "chat_template.jinja")
    with open(args.chat_template, encoding="utf-8") as f:
        chat_template = f.read()

    print(f"Loading model {args.model} ...", flush=True)
    t0 = time.time()
    llm = Llama(
        model_path=args.model,
        n_ctx=args.n_ctx,
        n_threads=args.n_threads,
        chat_template=chat_template,
        verbose=False,
    )
    print(f"Model loaded in {time.time() - t0:.1f}s", flush=True)

    docs = load_corpus(args.corpus)
    bm25 = BM25(docs)
    tools = LocalTools(docs, bm25)
    agent = Agent(llm, tools, max_turns=args.max_turns, max_tool_calls=args.max_tool_calls,
                  max_tokens_per_turn=args.max_tokens_per_turn)

    with open(args.tasks, encoding="utf-8") as f:
        tasks = json.load(f)["tasks"]
    if args.only:
        tasks = [t for t in tasks if t["id"] in args.only]

    os.makedirs(args.out, exist_ok=True)
    summary = []
    for task in tasks:
        print(f"\n=== {task['id']} ({task['kind']}): {task['question']}", flush=True)
        answer, record = agent.run(task["question"])
        record["task_id"] = task["id"]
        record["kind"] = task["kind"]
        record["expected"] = task["expected"]
        g = grade(task, record, {d["id"]: d for d in docs})
        record["grade"] = g
        with open(os.path.join(args.out, f"{task['id']}.json"), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        print(f"  verdict={g['verdict']} checks={g['checks_passed']}/{g['checks_total']} "
              f"read_support={g['read_support_doc']} read_distractor={g['read_distractor_doc']} "
              f"searches={record['search_calls']} terminal={record['webterminal_calls']} "
              f"wall={record['wall_seconds']:.0f}s tokens={record['prompt_tokens']}+{record['completion_tokens']}",
              flush=True)
        print(f"  answer: {answer[:300]}", flush=True)
        summary.append({"id": task["id"], "kind": task["kind"], **g,
                        "search_calls": record["search_calls"],
                        "webterminal_calls": record["webterminal_calls"],
                        "wall_seconds": round(record["wall_seconds"], 1),
                        "prompt_tokens": record["prompt_tokens"],
                        "completion_tokens": record["completion_tokens"],
                        "final_answer": answer})
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone. {sum(1 for s in summary if s['verdict']=='correct')}/{len(summary)} correct. "
          f"Results in {args.out}/", flush=True)


if __name__ == "__main__":
    main()
