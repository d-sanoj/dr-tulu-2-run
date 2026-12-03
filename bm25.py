"""Minimal BM25 retrieval over a local JSONL corpus.

Written for the DR Tulu 2 run: no external dependencies, no model code.
Implements the classic BM25 ranking (Robertson et al.) with k1=1.5, b=0.75.
"""

import json
import math
import re

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


class BM25:
    def __init__(self, docs):
        """docs: list of dicts with 'id', 'title', 'url', 'text'."""
        self.docs = docs
        self.doc_len = []
        self.term_freq = []
        self.doc_freq = {}
        for doc in docs:
            text = doc["title"] + " " + doc["text"]
            tokens = tokenize(text)
            self.doc_len.append(len(tokens))
            freq = {}
            for tok in tokens:
                freq[tok] = freq.get(tok, 0) + 1
            self.term_freq.append(freq)
            for tok in freq:
                self.doc_freq[tok] = self.doc_freq.get(tok, 0) + 1
        self.n = len(docs)
        self.avg_len = sum(self.doc_len) / max(1, self.n)

    def score(self, query, k1=1.5, b=0.75):
        qtokens = tokenize(query)
        scores = []
        for i, doc in enumerate(self.docs):
            s = 0.0
            dl = self.doc_len[i]
            for tok in qtokens:
                df = self.doc_freq.get(tok, 0)
                if df == 0:
                    continue
                idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
                tf = self.term_freq[i].get(tok, 0)
                s += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / self.avg_len))
            scores.append(s)
        return scores

    def search(self, query, top_k=5):
        scores = self.score(query)
        ranked = sorted(range(self.n), key=lambda i: -scores[i])
        return [(self.docs[i], scores[i]) for i in ranked[:top_k] if scores[i] > 0]


def load_corpus(path):
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


def snippet(text, query, width=300):
    """Return a window of `text` around the first query-term hit."""
    tokens = tokenize(query)
    low = text.lower()
    best = -1
    for tok in tokens:
        pos = low.find(tok)
        if pos != -1 and (best == -1 or pos < best):
            best = pos
    if best == -1:
        return text[:width]
    start = max(0, best - 80)
    end = min(len(text), best + width)
    out = text[start:end]
    if start > 0:
        out = "..." + out
    if end < len(text):
        out = out + "..."
    return out
