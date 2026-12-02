"""semseek: semantic search for code and documents (PDF, Word, PowerPoint, Excel), locally on your GPU.

    semseek where is the PIN validated          search the current repo (indexes or updates it if needed)
    semseek -C ~/src/other cash register close  search another directory
    semseek -f src/users.ts password reset      search inside one file (several hits from it)
    semseek -f src/admin user sign-up           search only inside that folder
    semseek -f docs/manual.pdf refund policy    search inside a document
    semseek -n 10 --paths-only ...              more results, no preview
    semseek --index                             only (re)index the directory

The index lives in ~/.cache/semseek/<hash of the directory>/ and is updated per file: only chunks from files that
changed are re-embedded (checked by mtime+size, then by content hash).
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from semseek.docs import chunk_units, describe, extract, is_document

EMBEDDER = "Qwen/Qwen3-Embedding-0.6B"
QUERY_INSTRUCTION = ("Instruct: Given a developer's question about a codebase, retrieve the code snippets "
                     "or document passages that answer it\nQuery:")
RERANKER = "Qwen/Qwen3-Reranker-0.6B"
RERANK_INSTRUCTION = ("Given a developer's question about a codebase, judge whether the code snippet or document "
                      "passage answers it")
RERANK_CANDIDATES = 40            # how many chunks go from vector search to the reranker
LINES, OVERLAP = 40, 10           # target chunk size and overlap (when splitting), in lines
MAX_LINES = 70                    # functions longer than this are split into windows
MIN_CHARS = 40                    # chunks with fewer non-blank meaningful chars are dropped
DOC_TARGET_CHARS, DOC_MAX_CHARS = 1_200, 2_000   # chunk size for documents (PDF, Word, PowerPoint, Excel)
FORMAT = 1                        # bump to force a full reindex
MAX_TOKENS = 512                  # per-chunk truncation
TOKENS_PER_BATCH = 16_384         # GPU batch size in tokens (halved automatically if it hits the VRAM cap)
MAX_VRAM_GIB = float(os.environ.get("SEMSEEK_MAX_VRAM_GIB", 5.5))
MAX_BYTES = 300_000
CACHE = Path(os.environ.get("SEMSEEK_CACHE", Path.home() / ".cache" / "semseek"))

SKIP_DIRS = {".git", "node_modules", "dist", "build", ".venv", "venv", "__pycache__", ".next", "target",
             "vendor", ".cache", "coverage", ".turbo", ".idea", ".vscode", "release", "generated"}
SKIP_NAMES = {"package-lock.json", "pnpm-lock.yaml", "yarn.lock", "uv.lock", "poetry.lock", "Cargo.lock",
              "composer.lock", "go.sum"}
SKIP_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".svg", ".zip", ".gz", ".tar", ".db",
            ".sqlite", ".woff", ".woff2", ".ttf", ".otf", ".mp3", ".mp4", ".wav", ".exe", ".dll", ".so",
            ".pyc", ".bin", ".safetensors", ".pt", ".npy", ".map", ".lock", ".min.js", ".min.css"}


def log(msg: str):
    print(f"[semseek] {msg}", file=sys.stderr)


# ---------- files and chunks ----------

def list_files(root: Path) -> list[str]:
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others",
                              "--exclude-standard"], capture_output=True, check=True).stdout
        paths = [p for p in out.decode().split("\0") if p]
    except (subprocess.CalledProcessError, FileNotFoundError):
        paths = []
        for d, subdirs, names in os.walk(root):
            subdirs[:] = [s for s in subdirs if s not in SKIP_DIRS and not s.startswith(".")]
            paths += [os.path.relpath(os.path.join(d, n), root) for n in names]
    keep = []
    for rel in paths:
        p = Path(rel)
        if any(part in SKIP_DIRS for part in p.parts[:-1]) or p.name in SKIP_NAMES:
            continue
        if any(p.name.endswith(e) for e in SKIP_EXT):
            continue
        keep.append(rel)
    return sorted(keep)


def read_text(path: Path) -> str | None:
    """File contents, or None if it is binary, minified or too large."""
    try:
        if path.stat().st_size > MAX_BYTES:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if b"\0" in data[:8192]:
        return None
    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if lines and max(map(len, lines)) > 2000:  # minified
        return None
    return text


_DECL = re.compile(
    r"^(export\s+)?(default\s+)?(public\s+|private\s+|protected\s+|static\s+|readonly\s+|abstract\s+|pub(\(\w+\))?\s+)*"
    r"(async\s+)?(function\*?\s|class\s|interface\s|type\s+\w+\s*=|enum\s|const\s|let\s|var\s|def\s|fn\s|func\s|"
    r"impl\b|struct\s|trait\s|module\s|namespace\s|"
    r"get\s+\w+\s*\(|set\s+\w+\s*\(|\w+\s*(<[^>]*>)?\s*\()")
_NOT_DECL = re.compile(r"^(if|for|while|switch|catch|return|await|throw|else|do|try|new|super|this|console)\b")
_ATTACHED = re.compile(r"^(@|//|/\*|\*|#(?!!)|\"\"\"|''')")   # decorators and comments stick to what follows
_TRIVIAL = re.compile(r"^(//|/\*|\*|#|import\s|from\s+\S+\s+import\s|export\s*\{\s*\}|[{}()\[\];,]*$)")


def _indent(line: str) -> int:
    return len(line.expandtabs(4)) - len(line.lstrip())


def _boundaries(lines: list[str]) -> list[int]:
    """Line indices where a top-level or class-member declaration starts (indent ≤ 4),
    moved up to include its decorators and comments."""
    out = [0]
    for i, line in enumerate(lines):
        s = line.strip()
        if not s or _indent(line) > 4 or _NOT_DECL.match(s) or not (_DECL.match(s) or s.startswith("@")):
            continue
        j = i
        while j > 0 and lines[j - 1].strip() and _ATTACHED.match(lines[j - 1].strip()) and _indent(lines[j - 1]) <= 4:
            j -= 1
        if j > out[-1]:
            out.append(j)
    return out


def chunk(path: str, text: str) -> list[tuple[int, int, str]]:
    """Chunks that follow the code structure: one function/method/class per chunk, merging small ones up to
    ~LINES and splitting the ones longer than MAX_LINES with a sliding window (LINES, OVERLAP).
    Returns (first_line, last_line, text_to_embed), 1-based and inclusive."""
    lines = text.splitlines()
    if not lines:
        return []
    cuts = _boundaries(lines) + [len(lines)]
    ranges, start = [], None
    for a, b in zip(cuts, cuts[1:]):
        if start is None:
            start = a
        if b - start >= LINES or b - a > MAX_LINES:            # close the accumulated chunk
            if a > start and b - start > MAX_LINES:
                ranges.append((start, a))
                start = a
            if b - start > MAX_LINES:                           # huge segment: sliding window
                i = start
                while i < b:
                    ranges.append((i, min(i + LINES, b)))
                    if i + LINES >= b:
                        break
                    i += LINES - OVERLAP
            else:
                ranges.append((start, b))
            start = None
    if start is not None:
        ranges.append((start, len(lines)))
    chunks = []
    for a, b in ranges:
        useful = [l for l in lines[a:b] if not _TRIVIAL.match(l.strip())]
        if len("".join("".join(useful).split())) < MIN_CHARS:  # only comments/imports/`export { };`
            continue
        chunks.append((a + 1, b, chunk_header(path, a + 1, b) + "\n".join(lines[a:b])))
    return chunks


def chunk_header(path: str, first: int, last: int) -> str:
    return f"// file: {path} (lines {first}-{last})\n"


def load(path: Path, rel: str) -> tuple[str, list[tuple[int, int, str]]] | None:
    """(content hash, chunks) of any supported file, or None if it cannot or should not be indexed."""
    if is_document(rel):
        units = extract(path)
        if not units:
            return None
        sha = hashlib.sha1(path.read_bytes()).hexdigest()
        chunks = []
        for first, last in chunk_units(units, DOC_TARGET_CHARS, DOC_MAX_CHARS):
            part = units[first - 1:last]
            body = "\n".join(t for t, _ in part)
            if len("".join(body.split())) >= MIN_CHARS:
                header = f"// file: {rel} ({describe(part[0][1], part[-1][1])})\n"
                chunks.append((first, last, header + body))
        return sha, chunks
    text = read_text(path)
    if text is None:
        return None
    return hashlib.sha1(text.encode()).hexdigest(), chunk(rel, text)


def chunk_lines(root: Path, path: str, first: int, last: int) -> list[tuple[str, str]]:
    """The chunk as (label, text) pairs: line numbers for text files, page/slide/row/¶ for documents."""
    try:
        if is_document(path):
            units = extract(root / path) or []
            return [(describe(w, w), t) for t, w in units[first - 1:last]]
        lines = (root / path).read_text(errors="replace").splitlines()[first - 1:last]
        return [(str(first + k), line) for k, line in enumerate(lines)]
    except OSError:
        return []


def location(root: Path, path: str, first: int, last: int) -> str:
    if is_document(path):
        units = extract(root / path) or []
        if first - 1 < len(units) and last - 1 < len(units):
            return describe(units[first - 1][1], units[last - 1][1])
        return "?"
    return f"lines {first}-{last}"


def chunk_text(root: Path, path: str, first: int, last: int) -> str:
    body = "\n".join(t for _, t in chunk_lines(root, path, first, last))
    if is_document(path):
        return f"// file: {path} ({location(root, path, first, last)})\n{body}"
    return chunk_header(path, first, last) + body


# ---------- models ----------

class Embedder:
    def __init__(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        from transformers.utils import logging
        logging.set_verbosity_error()
        logging.disable_progress_bar()
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, MAX_VRAM_GIB * 2**30 / total))
        self.tok = AutoTokenizer.from_pretrained(EMBEDDER, padding_side="left")
        self.model = AutoModel.from_pretrained(
            EMBEDDER, dtype=torch.bfloat16 if self.device == "cuda" else torch.float32).to(self.device).eval()

    def encode(self, texts: list[str], progress=False) -> np.ndarray:
        torch = self.torch
        lengths = [len(self.tok(t, truncation=True, max_length=MAX_TOKENS)["input_ids"]) for t in texts]
        order = np.argsort(lengths)[::-1]  # longest first: if something does not fit, it fails early
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float16)
        i, done, budget = 0, 0, TOKENS_PER_BATCH
        while i < len(order):
            n = max(1, budget // lengths[order[i]])
            batch = order[i:i + n]
            enc = self.tok([texts[j] for j in batch], padding=True, truncation=True, max_length=MAX_TOKENS,
                           return_tensors="pt").to(self.device)
            try:
                with torch.inference_mode():
                    h = self.model(**enc).last_hidden_state[:, -1]   # last-token pooling (left padding)
                    h = torch.nn.functional.normalize(h.float(), dim=-1)
            except torch.OutOfMemoryError:
                if n == 1:
                    raise
                del enc
                torch.cuda.empty_cache()
                budget //= 2                                         # hit the VRAM cap: smaller batches
                continue
            out[batch] = h.cpu().numpy().astype(np.float16)
            i += n
            done += len(batch)
            if progress:
                print(f"\r  {done}/{len(texts)} chunks", end="", file=sys.stderr, flush=True)
        if progress:
            print(file=sys.stderr)
        return out


class Reranker:
    """Qwen3-Reranker: reads <question, chunk> together and returns P("yes") that the chunk answers it."""

    PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
              "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
    SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __init__(self, torch):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(RERANKER, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            RERANKER, dtype=torch.bfloat16 if self.device == "cuda" else torch.float32).to(self.device).eval()
        self.yes = self.tok.convert_tokens_to_ids("yes")
        self.no = self.tok.convert_tokens_to_ids("no")

    def score(self, query: str, texts: list[str]) -> np.ndarray:
        torch = self.torch
        inputs = [f"{self.PREFIX}<Instruct>: {RERANK_INSTRUCTION}\n<Query>: {query}\n<Document>: {t}{self.SUFFIX}"
                  for t in texts]
        scores, budget, i = np.zeros(len(texts), dtype=np.float32), TOKENS_PER_BATCH // 2, 0
        while i < len(inputs):
            batch = inputs[i:i + max(1, budget // (MAX_TOKENS + 128))]
            enc = self.tok(batch, padding=True, truncation=True, max_length=MAX_TOKENS + 128,
                           return_tensors="pt").to(self.device)
            try:
                with torch.inference_mode():
                    logits = self.model(**enc).logits[:, -1, [self.no, self.yes]].float()
            except torch.OutOfMemoryError:
                if len(batch) == 1:
                    raise
                del enc
                torch.cuda.empty_cache()
                budget //= 2
                continue
            scores[i:i + len(batch)] = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            i += len(batch)
        return scores


# ---------- index ----------

def index_dir(root: Path) -> Path:
    return CACHE / hashlib.sha1(str(root).encode()).hexdigest()[:12]


def load_index(d: Path):
    try:
        meta = json.loads((d / "meta.json").read_text())
        vec = np.load(d / "vec.npy")
        if (meta.get("model") == EMBEDDER and meta.get("format") == FORMAT
                and meta.get("lines") == [LINES, OVERLAP] and len(meta["chunks"]) == len(vec)):
            return meta, vec
    except (OSError, ValueError, KeyError):
        pass
    return None, None


def update_index(root: Path, get_embedder, verbose=True):
    """Bring the index of `root` up to date and return (meta, vectors).
    The embedder is only loaded if something has to be (re)computed."""
    d = index_dir(root)
    meta, vec = load_index(d)
    old = meta["files"] if meta else {}
    files, chunks, rows, new_texts, new_pos = {}, [], [], [], []
    for rel in list_files(root):
        p = root / rel
        try:
            st = p.stat()
        except OSError:
            continue
        stamp = [st.st_mtime_ns, st.st_size]
        prev = old.get(rel)
        if prev and prev["stamp"] == stamp:
            files[rel] = prev
            continue
        loaded = load(p, rel)
        if loaded is None:
            continue
        sha, parts = loaded
        if prev and prev["sha"] == sha:
            files[rel] = {**prev, "stamp": stamp}
            continue
        files[rel] = {"stamp": stamp, "sha": sha, "new": True, "chunks": parts}

    # reuse rows of unchanged files; collect new chunks to embed
    rows_by_file = {}
    if meta:
        for k, c in enumerate(meta["chunks"]):
            rows_by_file.setdefault(c[0], []).append(k)
    for rel, f in files.items():
        if f.pop("new", False):
            for first, last, text in f.pop("chunks"):
                new_pos.append(len(chunks))
                chunks.append([rel, first, last])
                rows.append(None)
                new_texts.append(text)
        else:
            for k in rows_by_file.get(rel, []):
                chunks.append(meta["chunks"][k])
                rows.append(k)

    if meta is not None and not new_texts and len(chunks) == len(meta["chunks"]):
        return meta, vec
    new_vec = np.zeros((len(chunks), 1024), dtype=np.float16)
    for k, r in enumerate(rows):
        if r is not None:
            new_vec[k] = vec[r]
    if new_texts:
        emb = get_embedder()
        if verbose:
            log(f"indexing {len(new_texts)} new or changed chunks of {root} on {emb.device}…")
        t = time.time()
        new_vec[new_pos] = emb.encode(new_texts, progress=verbose)
        if verbose:
            log(f"{len(new_texts)} chunks in {time.time() - t:.1f} s")
    meta = {"root": str(root), "model": EMBEDDER, "format": FORMAT, "lines": [LINES, OVERLAP],
            "files": files, "chunks": chunks}
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(meta))
    np.save(d / "vec.npy", new_vec)
    return meta, new_vec


# ---------- search ----------

def preview(root: Path, path: str, first: int, last: int, q=None, embedder=None, n=4) -> list[tuple[str, str]]:
    """Lines to show under a result. Code: the first n meaningful lines (the chunk starts at a declaration).
    Documents: chunks are long prose, so the n lines closest to the query, in document order."""
    lines = chunk_lines(root, path, first, last)
    if is_document(path):
        if q is not None and embedder is not None and len(lines) > n:
            sims = embedder.encode([t for _, t in lines]).astype(np.float32) @ q
            keep = sorted(np.argsort(-sims)[:n])
            lines = [lines[k] for k in keep]
        out = []
        for label, line in lines[:n]:
            out.append(("" if out and out[-1][0] == label else label, line.strip()[:160]))
        return [(label if label else "", line) for label, line in out]
    out = []
    for label, line in lines:
        s = line.strip()
        if not s or s.startswith(("import ", "from ", "#!", "//", "/*", "*", "'use", '"use')) or s in "{}()[];":
            continue
        out.append((label, line.rstrip()[:140]))
        if len(out) >= n:
            break
    return out


def git_root(path: Path) -> Path:
    try:
        return Path(subprocess.run(["git", "-C", str(path), "rev-parse", "--show-toplevel"],
                                   capture_output=True, text=True, check=True).stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return path


def main():
    ap = argparse.ArgumentParser(prog="semseek", description="Semantic code search that runs locally on your GPU.")
    ap.add_argument("query", nargs="*", help="what you are looking for, in plain language (any language)")
    ap.add_argument("-f", metavar="PATH", help="search only inside this file or folder")
    ap.add_argument("-C", dest="dir", default=".", help="directory to search (default: current, up to its git root)")
    ap.add_argument("-n", type=int, default=5, help="number of results (default: 5)")
    ap.add_argument("--paths-only", action="store_true", help="no code preview")
    ap.add_argument("--json", action="store_true", help="JSON output (for scripts and agents)")
    ap.add_argument("--rerank", action="store_true",
                    help=f"rerank the top {RERANK_CANDIDATES} with Qwen3-Reranker (+~4 s, more VRAM)")
    ap.add_argument("--index", action="store_true", help="only index/update, do not search")
    a = ap.parse_args()

    scope = None
    if a.f:
        scope = Path(a.f).expanduser()
        if not scope.exists():
            sys.exit(f"[semseek] -f {a.f}: no such file or directory")
        if not a.query:
            sys.exit("[semseek] -f needs a query")

    cache = {}

    def get_embedder() -> Embedder:
        if "e" not in cache:
            t = time.time()
            cache["e"] = Embedder()
            log(f"model loaded in {time.time() - t:.1f} s")
        return cache["e"]

    query = " ".join(a.query)
    one_per_file = True
    if scope is not None and scope.is_file():
        # single file: chunk and embed it on the fly (few chunks, always fresh, no index needed)
        root, path = Path.cwd(), str(scope)
        loaded = load(scope, path)
        if loaded is None:
            sys.exit(f"[semseek] {scope}: unsupported, unreadable, binary, minified or too large")
        parts = loaded[1]
        if not parts:
            sys.exit(f"[semseek] {scope}: nothing to search in")
        meta = {"chunks": [[path, first, last] for first, last, _ in parts]}
        vec = get_embedder().encode([t for _, _, t in parts])
        one_per_file = False
    else:
        base = scope.resolve() if scope is not None else Path(a.dir).resolve()
        root = git_root(base)
        meta, vec = update_index(root, get_embedder)
        if a.index or not query:
            log(f"{len(meta['files'])} files, {len(meta['chunks'])} chunks · index at {index_dir(root)}")
            return
        if scope is not None and base != root:                  # folder inside the repo: only its files
            prefix = str(base.relative_to(root)) + "/"
            keep = [k for k, c in enumerate(meta["chunks"]) if c[0].startswith(prefix)]
            if not keep:
                sys.exit(f"[semseek] nothing indexed under {scope}")
            meta, vec = {"chunks": [meta["chunks"][k] for k in keep]}, vec[keep]

    q = get_embedder().encode([QUERY_INSTRUCTION + query])[0].astype(np.float32)
    sims = vec.astype(np.float32) @ q                           # cosine: everything is normalized
    candidates = [(float(sims[k]), *meta["chunks"][k]) for k in np.argsort(-sims)[:RERANK_CANDIDATES]]

    if a.rerank:                                                # second pass: the reranker reads query + chunk
        t = time.time()
        rr = Reranker(get_embedder().torch)
        scores = rr.score(query, [chunk_text(root, p, f, l) for _, p, f, l in candidates])
        candidates = sorted(((float(s), p, f, l) for s, (_, p, f, l) in zip(scores, candidates)), reverse=True)
        log(f"reranked {len(candidates)} candidates in {time.time() - t:.1f} s")

    seen, results = set(), []
    for s, p, first, last in candidates:
        if one_per_file and p in seen:                          # best chunk of each file only
            continue
        seen.add(p)
        results.append((s, p, first, last))
        if len(results) >= a.n:
            break

    if a.json:
        print(json.dumps([{"score": round(s, 3), "path": p, "location": location(root, p, f, l),
                           **({} if is_document(p) else {"lines": [f, l]})} for s, p, f, l in results],
                         ensure_ascii=False, indent=1))
        return
    color = sys.stdout.isatty()
    B, D, R = ("\033[1;36m", "\033[2m", "\033[0m") if color else ("", "", "")
    for s, p, first, last in results:
        where = location(root, p, first, last)
        print(f"{B}{p}{'' if is_document(p) else f':{first}'}{R}  {D}({where}, {s:.3f}){R}")
        if not a.paths_only:
            shown = preview(root, p, first, last, q, cache.get("e"))
            width = max([5] + [len(label) for label, _ in shown])
            for label, line in shown:
                print(f"  {D}{label:>{width}}{R}  {line}")
            print()


if __name__ == "__main__":
    main()
