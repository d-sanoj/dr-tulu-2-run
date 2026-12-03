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
python -c "from huggingface_hub import hf_hub_download; \
  hf_hub_download('bartowski/allenai_DR-Tulu2-4B-GGUF', \
  'allenai_DR-Tulu2-4B-Q4_K_M.gguf', local_dir='models')"
```

## Run

```bash
python run_tasks.py --model models/allenai_DR-Tulu2-4B-Q4_K_M.gguf
```

## Honest limits

- The corpus is mine, not Ai2's benchmarks: 30 documents, 5 tasks. This
  measures whether the agent searches, reads, and answers faithfully on
  small tasks — it does not reproduce Ai2's 49.3 benchmark average.
- The harness is my re-implementation of the documented tool interface,
  not Ai2's Verifiers/vLLM client (which needs a GPU and Docker).
- Tool budget here is 25 calls and 20 turns per task, not the 150 calls
  the release trains with; context is 8,192 tokens, not 128,000.
- Grading is mechanical string matching plus a human review of each
  transcript. No OpenAI API key was used for grading.
```

