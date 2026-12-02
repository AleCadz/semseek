# semseek

**grep by meaning.** Ask your codebase a question in plain language and get the file and line that answers it,
even when your words and the code's names have nothing in common. Runs **100% locally on your GPU**.

```console
$ semseek where are new users created
src/admin/users.resolver.ts:343  (lines 343-389, 0.681)
    343  @Mutation(() => User)
    344  async CreateUser(
    345    @Arg('input') input: UserInput,
    346    @Ctx() { orm }: Context,
```

`grep CreateUser` only helps once you already know the name. semseek maps *"where are new users created"* →
`CreateUser`, *"merge two tables' bills"* → `MergeModal.tsx`, *"adjust stock after a physical count"* →
`StockModal.tsx`. It also works across languages: ask in Spanish, German or Japanese about code written in English.

It reads **documents** too: PDF, Word (`.docx`), PowerPoint (`.pptx`) and Excel (`.xlsx`). Results point at the page,
slide, paragraph or spreadsheet row, and the preview shows the lines closest to your question:

```console
$ semseek what happens when the card issuer declines a payment
docs/payments-integration.pdf  (pp. 57-58, 0.694)
  p. 57  D Transaction declined by the card issuer (production mode)
         R Transaction or command rejected by the platform
```

[Versión en español](README.es.md)

## Why semseek

- **Private by design.** Your code and your questions never leave your machine. Models are downloaded once from
  Hugging Face; after that it works offline.
- **Puts your idle GPU to work.** On an RTX 4050 Laptop it embeds about 26 chunks per second, roughly 50× faster than
  the CPU. A 6 GB card is enough.
- **Incremental index.** After the first run it only re-embeds the files that changed, so it stays fresh for free.
- **Structure-aware.** Chunks follow functions, methods and classes, so a hit points at the right function, not at an
  arbitrary block of 60 lines.
- **Code and documents.** Specs, manuals, decks and spreadsheets next to the code are searched with the same question.
- **Agent-friendly.** `--json` gives coding agents (Claude Code, Cursor, scripts) a way to find code by meaning
  before they reach for grep.

## Install

You need [uv](https://docs.astral.sh/uv/). An NVIDIA GPU with CUDA makes it fast; without one it runs on the CPU, but
much slower.

```bash
uv tool install git+https://github.com/AleCadz/semseek
```

The first search downloads `Qwen/Qwen3-Embedding-0.6B` (~1.2 GB).

## Usage

```bash
semseek where is the PIN validated              # search the current repo (indexes it on first use)
semseek -f src/auth.ts password reset           # only inside this file (several hits from it)
semseek -f src/admin user sign-up               # only inside this folder
semseek -f docs/manual.pdf refund policy         # inside a PDF, Word, PowerPoint or Excel file
semseek -C ~/src/other-repo retry on connection loss
semseek -n 10 --paths-only payment error handling
semseek --json where are invoices numbered      # machine-readable output
semseek --rerank ...                            # second pass with a reranker (see below)
semseek --index                                 # only index/update, no search
```

| Flag | What it does | Default |
|---|---|---|
| `-f PATH` | Search only inside a file or folder | whole repo |
| `-C DIR` | Search another directory (walks up to its git root) | current directory |
| `-n N` | Number of results: one per file, except with `-f file` | 5 |
| `--paths-only` | No preview | off |
| `--json` | JSON output: `score`, `path`, `location`, plus `lines` for text files | off |
| `--rerank` | Rerank the top 40 with `Qwen3-Reranker-0.6B` | off |
| `--index` | Only index/update | off |

Environment variables:

| Variable | What it sets | Default |
|---|---|---|
| `SEMSEEK_CACHE` | Where indexes are stored | `~/.cache/semseek` |
| `SEMSEEK_MAX_VRAM_GIB` | VRAM cap | 5.5 |

**Tip:** describe what the code *does*, not what kind of file it is. *"Where are new users created"* works better
than *"the registration resolver"*.

## How it works

1. **List files** with `git ls-files`, so `.gitignore` is respected. Outside git it walks the tree and skips
   `node_modules`, `dist`, `.venv` and similar folders. Binaries, minified files, lockfiles and text files over 300 KB
   are ignored.
2. **Extract documents.** PDF text page by page, Word paragraphs and tables in order, PowerPoint slides with their
   tables and speaker notes, and Excel rows with their column names (`price: 12 | product: …`), free-text cells first.
   Documents up to 50 MB; spreadsheets up to 5,000 rows and 50 columns per sheet.
3. **Chunk by structure.** Each function, method or class becomes a chunk, together with its decorators and comments.
   Small ones are merged up to about 40 lines, and functions longer than 70 lines are split with a sliding window.
   Chunks with only imports, comments or `export {};` are dropped. Documents are chunked by about 1,200 characters,
   never mixing two Excel sheets.
4. **Embed** each chunk into a 1024-number vector with `Qwen3-Embedding-0.6B`. The file path is prepended, because
   names like `users/registration.ts` carry meaning too.
5. **Search.** The question is embedded with a retrieval instruction and compared with every chunk by cosine
   similarity. The best chunk of each file is shown. For documents, the preview lines are the ones closest to the
   question.

The index lives in `~/.cache/semseek/<hash of the repo path>/`: `vec.npy` (float16, 2 KB per chunk) and `meta.json`.
Your code itself is not copied. A repo with 1,400 files produces about 8,300 chunks and a 17 MB index, built in about
5 minutes on an RTX 4050 Laptop.

### What does `--rerank` do?

It adds a second model, a *reranker*, that reads the question together with each of the top 40 chunks and scores them
again. On a 15-question test over a real project:

| | Correct file ranked 1st | Correct file in top 5 | Time | Peak VRAM |
|---|---|---|---|---|
| Default | 7/15 | 15/15 | ~4 s | ~1.5 GB |
| `--rerank` | 9/15 | 13/15 | ~8 s | ~5.2 GB |

It improves the first hit but not always the top 5, so it is opt-in.

### Reading the scores

semseek always returns something, even when nothing relevant exists. As a rule of thumb, a real hit usually scores
0.05–0.1 above the rest. If every result sits in a narrow band (say 0.55–0.60), what you are looking for is probably
not there.

## Tips

**Cap its RAM on Linux.** If your machine is short on memory, run it under a systemd scope so a spike only kills
semseek:

```bash
systemd-run --user --scope -p MemoryMax=4G -p MemorySwapMax=0 semseek ...
```

**Go fully offline.** Once the models are downloaded, `export HF_HUB_OFFLINE=1` skips the update check on every run.

## Limitations

- Every search loads the model (~3 s; more if the OS evicted it from the disk cache). There is no server mode yet.
- It locates code by topic; it does not tell you whether the logic is correct.
- Scanned PDFs (images without a text layer) have no text to search; there is no OCR. Old formats (`.doc`, `.xls`,
  `.ppt`) and OpenDocument files are not read.
- Large spreadsheets get one result per file like everything else; use `-f sheet.xlsx` to see several matching rows.
- Structure-aware chunking uses heuristics tuned for TypeScript/JavaScript, Python, Go and Rust. Other languages fall
  back to line windows.

## License

[MIT](LICENSE)
