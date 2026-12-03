"""Verify the rendered prompt matches the model's documented tool format.

Renders the official chat_template.jinja (from allenai/DR-Tulu2-4B) with the
release system prompt, the two tool schemas, and one user question, and
prints the exact prompt the model will see. This checks the <tools> block
and <tool_call> format before any tokens are generated.
"""

import json
import sys

import jinja2

SYSTEM_PROMPT = (
    "You are a deep research agent. You have two tools.\n\n"
    "`search(query)` discovers candidate documents and URLs. Its output contains only tiny snippets.\n\n"
    "`webterminal(command)` reads document content. After search returns a plausible URL, inspect it with "
    "webterminal before relying on it or citing it. Use focused pipelines such as "
    "`browse <url> | rg -n -i '<pattern>'` or `browse <url> | head -n 80`; a bare `browse <url>` is only for "
    "an initial scan."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Find candidate web sources for a query.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "webterminal",
            "description": "Open a source URL and inspect its page contents with a terminal pipeline.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


def main():
    template_src = open("model-card/chat_template.jinja", encoding="utf-8").read()
    env = jinja2.Environment()
    env.filters["tojson"] = lambda v: json.dumps(v)
    template = env.from_string(template_src)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "What average accuracy did DR-Tulu2-4B score across the ten benchmarks?"},
    ]
    rendered = template.render(
        messages=messages,
        tools=TOOLS,
        add_generation_prompt=True,
        add_vision_id=False,
    )
    print(rendered)
    print("\n--- checks ---")
    print("has <tools> block:", "<tools>" in rendered)
    print("has <tool_call> format note:", "<tool_call>" in rendered)
    print("has <think> generation prompt:", rendered.rstrip().endswith("<think>"))
    print("prompt chars:", len(rendered))


if __name__ == "__main__":
    main()
