# Local LLM Test (Ollama)

This folder tests a local Ollama model independently of HW1 and HW2. The test
uses Python's standard library and does not add Python package dependencies.

## Hardware and model

The checked machine is a MacBook Pro with Apple M1 Pro, 10 CPU cores, 16 GB
unified memory, macOS 15.6.1, and Python 3.13.3. The default `llama3.2` model
is a suitable small starting point for this machine. Ollama's `llama3.2` tag
uses the 3B model; use `llama3.2:1b` if lower memory use or faster responses
are more important.

## Install or start Ollama

Ollama CLI 0.9.6 is already installed on the checked machine through Homebrew,
but the server was not running. If Ollama is not installed on another machine:

```bash
brew install ollama
```

Start the local server in a terminal and keep it running:

```bash
ollama serve
```

Alternatively, on macOS, install and launch the Ollama app from
<https://ollama.com/download>.

In another terminal, download the configured model:

```bash
ollama pull llama3.2
```

To use the smaller model instead, change `MODEL` in `config.py` to
`"llama3.2:1b"` and run `ollama pull llama3.2:1b`.

## Run the Python test

From the repository root:

```bash
.venv/bin/python LLM/test_llm.py
```

The Ollama server must be running first. Edit `config.py` to change the model,
prompt, base URL, or request timeout.

Expected output format:

```text
Model: llama3.2:latest
Prompt: In one short sentence, explain what information retrieval is.
Answer: <a generated answer>
```

The exact model tag and generated answer can vary. The test reports clear
errors if Ollama is unavailable, the configured model is not installed, the
request times out, or the server returns an invalid response.

## Read ClueWeb09 documents

`document_reader.py` reads the uncompressed WARC file configured by
`WARC_PATH` and validates IDs against `INDEX_DIR/documents.tsv`. It creates
`document_offsets.sqlite3` once, mapping the five-digit DocID used by HW1 to
the corresponding WARC record offset. Later reads seek directly to the
record, instead of rescanning the 1 GB corpus. The offset database is a
rebuildable local cache and is ignored by Git.

```python
from LLM.document_reader import DocumentReader

with DocumentReader() as reader:
    document = reader.get_document("10936")
    print(document["url"])
    print(document["text"])
```

The returned text has HTML tags and non-visible script/style content removed;
numbers and visible special tokens remain. Encoding fallbacks are indicated
by `encoding_fallback`. Missing IDs, read errors, and empty documents raise
specific exceptions.

Run the integration tests with:

```bash
.venv/bin/python -m unittest LLM.test_document_reader -v
```
