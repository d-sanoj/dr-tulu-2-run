# DR Tulu 2 run — local CPU evaluation

Runs Ai2's **DR-Tulu2-4B** (4B deep-research agent, Apache 2.0) on a CPU-only
VM against a small local corpus, using the same tool interface the release
documents: `search(query)` and `webterminal(command)`.

## What this is

- `corpus.jsonl` — 30 short documents I wrote from verified facts (DR Tulu 2
  paper/model card, the matrix-exponent preprint, the sine-portfolio repo,
  and Dec 2026 AI news), including 5 planted distractor documents with
  plausible-but-wrong figures.
- `tasks.json` — 5 research tasks with an answer key: factual lookup,
  comparison, multi-hop, list/synthesis, distractor resistance.
- `bm25.py` — minimal BM25 retrieval (no dependencies).
- `tools.py` — local `search` + `webterminal` (`browse` / `rg` / `grep` /
  `head` / `sed`) over the corpus.
- `agent.py` — the agent loop (llama-cpp-python, greedy decoding, the
  release's system prompt and Qwen tool-call format).
- `run_tasks.py` — runs the tasks, grades them mechanically, writes
  `results/<task>.json` transcripts and `results/summary.json`.

## Hardware

4 CPU threads, ~6 GB usable RAM, no GPU, 141 GB free disk. The model runs
as Bartowski's `Q4_K_M` GGUF via llama-cpp-python (CPU). Ai2's recommended
hardware is a 24 GB VRAM GPU with 32 GB RAM — this run is deliberately
below spec, which is part of the point: what a 4B research agent does on
ordinary hardware.

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install llama-cpp-python huggingface_hub
HF_XET_HIGH_PERFORMANCE=1 python -c "from huggingface_hub import hf_hub_download; \
  hf_hub_download('bartowski/allenai_DR-Tulu2-4B-GGUF', \
  'allenai_DR-Tulu2-4B-Q4_K_M.gguf', local_dir='models')"
```

Notes from the actual run (Dec 3, 2026, on the VM described above):
- PyPI serves only the llama-cpp-python **sdist** for this platform (no
  wheel), so it builds from source (~25 min C++ compile). Use
  `TMPDIR` on a big disk: /tmp here is a 512 MB tmpfs and the build
  fills it.
- The release's own `chat_template.jinja` (in the model card) must be
  passed explicitly — the GGUF embeds the stock Qwen3.5 template, which
  has no tool interface. `run_tasks.py` does this by default (it reads
  `../model-card/chat_template.jinja` relative to the work dir).
- llama-cpp-python's generic Jinja formatter does **not** parse the
  model's `<tool_call>` blocks; `agent.py` extracts them with a regex
  (and the `<think>` reasoning) and rebuilds the assistant message in
  the shape the template expects.
- Fastest thread count measured here: `--n-threads 2` (~4.2 tok/s;
  1 thread 3.0, 4 threads 2.2 — the shared CPU throttles 4 threads).

## Run

```bash
python run_tasks.py --model models/allenai_DR-Tulu2-4B-Q4_K_M.gguf --n-ctx 12288
```

## Results (Dec 3, 2026)

**4 of 5 correct, 1 partial** (mechanical grading + hand review of every
transcript). See `results/summary.json` and the per-task transcripts.

| Task | Verdict | Tool calls | Wall time |
|---|---|---|---|
| T1 factual lookup (49.3 average) | correct | 19 (5 search + 14 terminal) | 35.9 min |
| T2 comparison (GAIA 78.7 vs 78.0) | correct | 6 | 9.7 min |
| T3 multi-hop (who beat it on BrowseComp-Plus) | partial | 4 | 10.5 min |
| T4 list/synthesis (stage steps 400/200/100) | correct | 2 | 4.7 min |
| T5 distractor resistance ($17.52 vs $4,548) | correct | 4 | 10.0 min |

Headlines: the agent verifies what it reads (T1 summed the ten scores
itself; T5 caught a swapped-cost distractor by re-doing the arithmetic),
but it over-researches easy questions (19 calls for a factual lookup),
its final answers are long and sometimes truncated by the 512-token
per-turn cap, and on T3 it took Tongyi's without-summarizer score (53.0)
instead of the with-summarizer 53.6 and named the wrong agent. Two
earlier T1 attempts are archived in `results/archive/` (a 384-token cap
run, and a run that exposed a too-narrow `grep`/`rg` parser in
`tools.py`, since fixed).

## Honest limits

- The corpus is mine, not Ai2's benchmarks: 30 documents, 5 tasks. This
  measures whether the agent searches, reads, and answers faithfully on
  small tasks — it does not reproduce Ai2's 49.3 benchmark average.
- The harness is my re-implementation of the documented tool interface,
  not Ai2's Verifiers/vLLM client (which needs a GPU and Docker).
- Tool budget here is 25 calls and 20 turns per task, not the 150 calls
  the release trains with; context is 12,288 tokens, not 128,000; the
  model is Q4_K_M, not the BF16 Ai2 evaluated.
- Grading is mechanical string matching plus a human review of each
  transcript. No OpenAI API key was used for grading.
- The 512-token per-turn cap truncated two final answers (T1, T5).

