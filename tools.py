"""Search and webterminal tools for the local DR Tulu 2 run.

These replicate the *interface* of Ai2's harness tools (see the release's
prompt.json and tool descriptions) over a local document corpus:
  - search(query): returns candidate documents with title, URL, snippet.
  - webterminal(command): `browse <url>` reads a document; pipelines with
    `rg`/`grep`/`head`/`sed` select lines, exactly as the harness describes.
    Output is capped at 10,000 characters, as in the real harness.

This is original code written for this run. It does not import or call any
code from the allenai/dr-tulu2 repository.
"""

import re

from bm25 import snippet

MAX_OUTPUT_CHARS = 10_000


class LocalTools:
    def __init__(self, docs, bm25):
        self.docs = {d["url"]: d for d in docs}
        self.doc_list = docs
        self.bm25 = bm25
        self.search_calls = 0
        self.webterminal_calls = 0

    # ---- search ------------------------------------------------------
    def search(self, query, num_results=5):
        self.search_calls += 1
        hits = self.bm25.search(query, top_k=num_results)
        if not hits:
            return "No results found."
        lines = []
        for doc, score in hits:
            lines.append(f"Title: {doc['title']}")
            lines.append(f"URL: {doc['url']}")
            lines.append(f"Snippet: {snippet(doc['text'], query)}")
            lines.append("")
        return "\n".join(lines).strip()[:MAX_OUTPUT_CHARS]

    # ---- webterminal -------------------------------------------------
    def webterminal(self, command):
        self.webterminal_calls += 1
        command = (command or "").strip()
        if not command:
            return "Error: empty command."
        if "\n" in command:
            return "Error: command must be a single line."
        stages = [s.strip() for s in command.split(" | ")]
        if not stages or not stages[0].startswith("browse "):
            first = stages[0].split()[0] if stages and stages[0] else ""
            return f"Error: unsupported command '{first}'. Only 'browse <url>' pipelines are supported."
        url = stages[0][len("browse "):].strip()
        # Reject markdown links / angle brackets, as the harness instructs.
        if url.startswith("[") or url.startswith("<") or "(" in url.split()[0]:
            return "Error: pass the URL as raw text, not a Markdown link."
        doc = self.docs.get(url)
        if doc is None:
            return f"Error: no document at {url} in the local corpus."
        text = doc["text"]
        lines = text.split("\n")
        for stage in stages[1:]:
            lines, text = self._apply_stage(stage, lines, text)
            if isinstance(lines, str):  # error message
                return lines
        out = "\n".join(lines)
        if len(out) > MAX_OUTPUT_CHARS:
            out = out[:MAX_OUTPUT_CHARS] + "\n[output truncated at 10,000 characters]"
        return out

    def _apply_stage(self, stage, lines, text):
        # rg -n -i 'pattern'  or  rg -n -i pattern
        m = re.match(r"rg\s+-n\s+-i\s+(?:'([^']*)'|\"([^\"]*)\"|(\S+))$", stage)
        if m:
            pat = m.group(1) or m.group(2) or m.group(3)
            return self._grep(lines, pat), text
        # grep -n -i pattern
        m = re.match(r"grep\s+-n\s+-i\s+(?:'([^']*)'|\"([^\"]*)\"|(\S+))$", stage)
        if m:
            pat = m.group(1) or m.group(2) or m.group(3)
            return self._grep(lines, pat), text
        # grep -i pattern (no line numbers)
        m = re.match(r"grep\s+-i\s+(?:'([^']*)'|\"([^\"]*)\"|(\S+))$", stage)
        if m:
            pat = m.group(1) or m.group(2) or m.group(3)
            try:
                rx = re.compile(pat, re.IGNORECASE)
            except re.error as e:
                return f"Error: invalid pattern: {e}", text
            return [ln for ln in lines if rx.search(ln)], text
        # head -n N
        m = re.match(r"head\s+-n\s+(\d+)$", stage)
        if m:
            return lines[: int(m.group(1))], text
        # sed -n 'M,Np'  or  sed -n 'Mp'  or  sed -n 'M,$p'
        m = re.match(r"sed\s+-n\s+'(\d+)(?:,(\d+|\$))?p'$", stage)
        if m:
            start = int(m.group(1))
            end = m.group(2)
            end = len(lines) if end in (None, "$") else int(end)
            return lines[start - 1 : end], text
        cmd = stage.split()[0] if stage else ""
        return f"Error: unsupported pipeline stage '{cmd}'. Supported: rg, grep, head, sed.", text

    @staticmethod
    def _grep(lines, pat):
        try:
            rx = re.compile(pat, re.IGNORECASE)
        except re.error as e:
            return f"Error: invalid pattern: {e}"
        out = []
        for i, ln in enumerate(lines, start=1):
            if rx.search(ln):
                out.append(f"{i}:{ln}")
        return out
