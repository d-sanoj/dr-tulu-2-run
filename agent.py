"""Agent loop driving DR-Tulu2-4B (GGUF) with llama-cpp-python.

Replicates the released harness's *interface* from its documentation:
  - system prompt from the release's prompt.json (webterminal-plain-answer-v1)
  - two tools, search(query) and webterminal(command), declared in the
    model's own chat template (Qwen Hermes-style <tool_call> blocks)
  - greedy decoding, 8,192-token context, tool results returned as
    <tool_response> user messages

This file is original code written for this run. It does not import or call
any code from the allenai/dr-tulu2 repository.
"""

import json
import time

SYSTEM_PROMPT = (
    "You are a deep research agent. You have two tools.\n\n"
    "`search(query)` discovers candidate documents and URLs. Its output contains only tiny snippets.\n\n"
    "`webterminal(command)` reads document content. After search returns a plausible URL, inspect it with "
    "webterminal before relying on it or citing it. Use focused pipelines such as "
    "`browse <url> | rg -n -i '<pattern>'` or `browse <url> | head -n 80`; a bare `browse <url>` is only for "
    "an initial scan.\n\n"
    "WEBTERMINAL COMMAND SYNTAX: `command` must be one plain, single-line shell command. For `browse`, copy "
    "the URL as raw text: for example, `browse https://en.wikipedia.org/wiki/Desire_(film) | rg -n -i "
    "'2017|argentin'`. Never pass a Markdown link such as `[title](https://example.com)`, angle-bracket "
    "markup, escaped parentheses or backslashes, or a `\\` line continuation. Put literal spaces on both "
    "sides of every pipe (` | `).\n\n"
    "When using webterminal, it is important to search through a page multiple times with focused `rg`, "
    "`grep`, or `sed` commands. Webterminal output is constrained to 10,000 characters: make each command "
    "select the most relevant lines and surrounding context, otherwise its output may be truncated before "
    "the evidence you need.\n\n"
    "You have a limited budget of 25 total `search` and `webterminal` calls. You will receive a warning "
    "after your last allowed call. When that warning arrives, do not call another tool: consolidate the "
    "evidence already gathered and make your best attempt to answer the question."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Find candidate web sources for a query. Use this for discovery. The returned "
            "titles and snippets help select candidate URLs, but must not be treated as verified source evidence.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "webterminal",
            "description": "Open a source URL and inspect its page contents with a terminal pipeline. Use "
            "this after search: a search snippet is only a lead. Inspect the source itself with commands "
            "such as `browse <url> | rg -n -i pattern`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Single-line terminal command"},
                },
                "required": ["command"],
            },
        },
    },
]

FINAL_WARNING = (
    "You have used your last allowed tool call. Do not call another tool: consolidate the evidence "
    "already gathered and make your best attempt to answer the question."
)


class Agent:
    def __init__(self, llm, tools, max_turns=20, max_tool_calls=25, max_tokens_per_turn=1024):
        self.llm = llm
        self.tools = tools
        self.max_turns = max_turns
        self.max_tool_calls = max_tool_calls
        self.max_tokens_per_turn = max_tokens_per_turn

    def run(self, question):
        """Run one research task. Returns (final_answer, record dict)."""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        record = {
            "question": question,
            "turns": [],
            "tool_calls": 0,
            "search_calls": 0,
            "webterminal_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "wall_seconds": 0.0,
            "final_answer": None,
            "stopped_reason": None,
        }
        t0 = time.time()
        for turn in range(self.max_turns):
            if record["tool_calls"] >= self.max_tool_calls:
                messages.append({"role": "user", "content": FINAL_WARNING})
                record["stopped_reason"] = "tool_budget"
            resp = self.llm.create_chat_completion(
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.0,
                max_tokens=self.max_tokens_per_turn,
            )
            choice = resp["choices"][0]
            msg = choice["message"]
            usage = resp.get("usage", {})
            record["prompt_tokens"] += usage.get("prompt_tokens", 0)
            record["completion_tokens"] += usage.get("completion_tokens", 0)
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            tool_calls = msg.get("tool_calls") or []
            turn_rec = {
                "turn": turn,
                "reasoning": reasoning,
                "content": content,
                "tool_calls": [
                    {"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}
                    for tc in tool_calls
                ],
                "finish_reason": choice.get("finish_reason"),
            }
            record["turns"].append(turn_rec)
            messages.append(msg)
            if not tool_calls:
                record["final_answer"] = content
                record["stopped_reason"] = "answered"
                break
            for tc in tool_calls:
                name = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"]["arguments"])
                except (json.JSONDecodeError, TypeError):
                    args = {}
                record["tool_calls"] += 1
                if name == "search":
                    record["search_calls"] += 1
                    result = self.tools.search(args.get("query", ""))
                elif name == "webterminal":
                    record["webterminal_calls"] += 1
                    result = self.tools.webterminal(args.get("command", ""))
                else:
                    result = f"Error: unknown tool '{name}'."
                turn_rec.setdefault("tool_results", []).append(
                    {"name": name, "arguments": args, "result": result}
                )
                messages.append(
                    {"role": "tool", "tool_call_id": tc.get("id", name), "content": result}
                )
        else:
            record["stopped_reason"] = "max_turns"
        record["wall_seconds"] = time.time() - t0
        if record["final_answer"] is None:
            record["final_answer"] = ""
        return record["final_answer"], record
