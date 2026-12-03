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
import re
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

# --- Tool-call parsing -------------------------------------------------------
# llama-cpp-python's generic Jinja chat formatter does NOT parse <tool_call>
# blocks out of the model's raw text: it returns the whole generation as
# plain `content` with tool_calls=None (verified 2026-12-03: the model
# emitted a well-formed Hermes <tool_call> block and the library returned
# it verbatim as content). So this file extracts the calls itself. The
# model reliably emits the Hermes format from the release's template:
#   <tool_call>
#   <function=search>
#   <parameter=query>
#   ...query text...
#   </parameter>
#   </function>
#   </tool_call>
# Arguments are kept as a dict (not a JSON string): that is what the
# release's chat_template.jinja expects when it re-renders the history
# (it iterates tool_call.function.arguments|items).
TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([A-Za-z0-9_\-]+)>(.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
PARAM_RE = re.compile(
    r"<parameter=([A-Za-z0-9_\-]+)>\s*(.*?)\s*</parameter>",
    re.DOTALL,
)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def parse_model_output(content):
    """Split raw model text into (reasoning, text, tool_calls).

    reasoning: text inside <think>...</think> ('' if absent).
    text: content after </think> with <tool_call> blocks removed, stripped.
    tool_calls: list of {'name': str, 'arguments': dict}.
    """
    content = content or ""
    reasoning = ""
    m = THINK_RE.search(content)
    if m:
        reasoning = m.group(1).strip()
        rest = content[m.end():]
    elif "</think>" in content:
        # The generation prompt already ends with "<think>", so the model
        # emits the think text directly and only the closing tag appears.
        idx = content.index("</think>")
        reasoning = content[:idx].strip()
        rest = content[idx + len("</think>"):]
    else:
        rest = content
    tool_calls = []
    for tcm in TOOL_CALL_RE.finditer(rest):
        args = {}
        for pm in PARAM_RE.finditer(tcm.group(2)):
            args[pm.group(1)] = pm.group(2).strip()
        tool_calls.append({"name": tcm.group(1), "arguments": args})
    text = TOOL_CALL_RE.sub("", rest).strip()
    return reasoning, text, tool_calls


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
            raw_content = msg.get("content") or ""
            # Prefer the library's own tool_calls if it ever parses them;
            # otherwise extract the Hermes blocks ourselves (see above).
            llama_calls = msg.get("tool_calls") or []
            if llama_calls:
                reasoning = msg.get("reasoning_content") or ""
                content = raw_content
                tool_calls = []
                for tc in llama_calls:
                    fn = tc["function"]
                    a = fn["arguments"]
                    if isinstance(a, str):
                        try:
                            a = json.loads(a)
                        except json.JSONDecodeError:
                            a = {}
                    tool_calls.append({"name": fn["name"], "arguments": a})
            else:
                reasoning, content, tool_calls = parse_model_output(raw_content)
            turn_rec = {
                "turn": turn,
                "reasoning": reasoning,
                "content": content,
                "raw_content": raw_content,
                "tool_calls": tool_calls,
                "finish_reason": choice.get("finish_reason"),
            }
            record["turns"].append(turn_rec)
            # Rebuild the assistant message in the shape the release's
            # chat template expects: reasoning_content as a string and
            # tool_calls with arguments as a dict, so the history
            # re-renders as <think> + <tool_call> blocks.
            assistant_msg = {"role": "assistant", "content": content}
            if reasoning:
                assistant_msg["reasoning_content"] = reasoning
            if tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": f"call_{turn}_{i}",
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": tc["arguments"]},
                    }
                    for i, tc in enumerate(tool_calls)
                ]
            messages.append(assistant_msg)
            if not tool_calls:
                record["final_answer"] = content
                record["stopped_reason"] = "answered"
                print(f"    [turn {turn}] answered, {usage.get('completion_tokens', 0)} tok, "
                      f"{time.time() - t0:.0f}s elapsed", flush=True)
                break
            for i, tc in enumerate(tool_calls):
                name = tc["name"]
                args = tc["arguments"]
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
                    {"role": "tool", "tool_call_id": f"call_{turn}_{i}", "content": result}
                )
            print(f"    [turn {turn}] {len(tool_calls)} tool call(s) "
                  f"({', '.join(tc['name'] for tc in tool_calls)}), "
                  f"{usage.get('completion_tokens', 0)} tok, "
                  f"{time.time() - t0:.0f}s elapsed", flush=True)
        else:
            record["stopped_reason"] = "max_turns"
        record["wall_seconds"] = time.time() - t0
        if record["final_answer"] is None:
            record["final_answer"] = ""
        return record["final_answer"], record
