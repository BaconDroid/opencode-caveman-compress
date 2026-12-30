# opencode-caveman-compress

MLM-based text compression for LLM context optimization. Fork of [wilpel/caveman-compression](https://github.com/wilpel/caveman-compression) with additional features.

**Why use many token when few token do trick?**

## Features

- **MLM compression** using masked language models (RoBERTa for English, CamemBERT for French)
- **NLP fallback** for active languages when MLM is unavailable (spaCy-based)
- **Auto language detection** via fastText (170+ languages)
- **Dynamic presets** calibrated from NLP compression ratio
- **Sentence or text mode** for different compression contexts
- **Custom MLM models** via build argument
- **HTTP API** and **MCP server** for integration
- **Docker support** for easy deployment

## Quick Start

### Docker

Models are provisioned at build time, so the image is immutable and the
runtime is offline (it never downloads models). No volumes are mounted.

```bash
# Build (provisions the default en/fr models into the image)
docker build -t caveman-compression .

# Run
docker run -p 3000:3000 caveman-compression

# Build with an additional catalogue language (de/es)
docker build --build-arg LANGUAGES=en,fr,de -t caveman-compression .

# Or with docker-compose
docker-compose up -d
```

`LANGUAGES` and `CUSTOM_MLM_MODELS` are build arguments, not runtime settings.
During the build, `download_models.py` provisions the requested models and writes
a *language manifest* (`/app/models/languages.json`) recording exactly which
languages were successfully provisioned. The runtime reads that manifest and
never consults `LANGUAGES`/`CUSTOM_MLM_MODELS` environment variables, so the
active-language set is frozen to the image. The container runs as a non-root
user, is fully offline, and performs no model provisioning after build.

### API Usage

```bash
# Compress text (default: preset=lite, mode=sentence)
curl -X POST http://localhost:3000/compress \
  -H "Content-Type: application/json" \
  -d '{"text": "The reason your React component is re-rendering is likely because you are creating a new object reference on each render cycle."}'

# Response
{
  "compressed": "reason your React is re-rendering is likely creating a object reference on each render cycle.",
  "language": "en",
  "model": "caveman-mlm-en",
  "preset": "lite",
  "mode": "sentence",
  "original_size": 127,
  "compressed_size": 93,
  "compression_ratio": 0.73
}
```

## Presets

Presets are dynamically calibrated from NLP compression ratio. The NLP compressor removes stop words, determiners, and auxiliaries. MLM presets are calculated relative to NLP:

| Preset | Formula | Effect |
|--------|---------|--------|
| `lite` | = NLP | Similar to NLP compression (~30% removed) |
| `full` | = NLP × 1.5 | More aggressive (~45% removed) |
| `ultra` | = NLP × 2 | Maximum compression (~60% removed) |

**Default:** `lite` (fast, simple, effective)

## Modes

| Mode | NLP Context | MLM Context | Performance | Use Case |
|------|-------------|-------------|-------------|----------|
| `sentence` | Per sentence (sentence periods kept) | Word in sentence | Fast | Default, preserves structure |
| `text` | Whole document as one token stream (sentence periods dropped) | Word in text | Slower | Long texts, global context |

**Default:** `sentence`

## API Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `text` | string | required | Text to compress |
| `language` | string | auto | Language code (en, fr, de, etc.) |
| `preset` | string | `lite` | Compression preset: `lite`, `full`, `ultra` |
| `mode` | string | `sentence` | Compression mode: `sentence`, `text` |
| `method` | string | `mlm` | Compression method: `mlm`, `nlp` |

`text` is capped at `MAX_INPUT_LENGTH` characters, 4096 by default. The limit is
enforced at the transport boundary: `POST /compress` answers `413` and the MCP
tool answers with an `invalid_params` error, both before any inference runs.
Raise it with the `MAX_INPUT_LENGTH` environment variable if you need longer
inputs - the HTTP layer, the MCP layer and the backend read the same value, so
raising it in one place is enough.

### Method

- `mlm` (default): Uses MLM for active languages (the ones listed in
  `LANGUAGES`). Inactive languages are returned unchanged.
- `nlp`: Force NLP mode (spaCy-based, no MLM) for an active language. Supports
  both `mode: "sentence"` and `mode: "text"`, and only `preset: "lite"` (NLP has
  no preset levels).

### Negations

Negation words (English `not`, `no`, `never`, `none`, `nobody`, `nothing`,
`nowhere`, `neither`, `nor`, `without`, the `-n't` contractions; French `ne`,
`pas`, `jamais`, `sans`, `aucun`, `aucune`, `personne`, `ni`, `rien`, `non`)
are never removed by either method, because dropping them would invert the
meaning of the sentence. `protect_negations=True` is the default for both the
NLP and MLM compressors.

## Examples

### French

```bash
curl -X POST http://localhost:3000/compress \
  -H "Content-Type: application/json" \
  -d '{"text": "Bonjour, je travaille sur un projet complexe qui nécessite une attention particulière aux détails et une compréhension approfondie des exigences du client.", "preset": "lite"}'

# Response
{
  "compressed": "Bonjour, je travaille sur un projet complexe nécessite particulière détails et compréhension approfondie exigences du client.",
  "language": "fr",
  "model": "caveman-mlm-fr",
  "preset": "lite",
  "mode": "sentence",
  "original_size": 155,
  "compressed_size": 126,
  "compression_ratio": 0.81
}
```

### English

```bash
curl -X POST http://localhost:3000/compress \
  -H "Content-Type: application/json" \
  -d '{"text": "The reason your React component is re-rendering is likely because you are creating a new object reference on each render cycle.", "preset": "full"}'

# Response
{
  "compressed": "reason React is re-rendering is likely creating a reference on cycle.",
  "language": "en",
  "model": "caveman-mlm-en",
  "preset": "full",
  "mode": "sentence",
  "original_size": 127,
  "compressed_size": 69,
  "compression_ratio": 0.54
}
```

## Custom Models

Add custom MLM models via the `CUSTOM_MLM_MODELS` build argument (models are
provisioned during the build):

```bash
docker build \
  --build-arg LANGUAGES=en,fr,sv \
  --build-arg CUSTOM_MLM_MODELS='{"sv": {"model": "KB/bert-base-swedish-cased", "spacy": "sv_core_news_sm"}}' \
  -t caveman-compression .
```

Each custom entry must provide both a `model` and a `spacy` pipeline. Entries
missing either are skipped with a warning, and any language listed in
`LANGUAGES` without an available spaCy pipeline fails the build instead of
baking an image that cannot run. Custom models are baked into the image at
build time and recorded in the language manifest; the runtime never downloads
models.

## MCP Server

The MCP server exposes the same compression tools over the Model Context
Protocol, with two transports sharing one protocol core (`mcp_server.py`).

### Tools

| Tool | Description |
|------|-------------|
| `caveman_compress` | Compress text (`text` required; `language`, `preset`, `mode`, `method` optional) |
| `caveman_stats` | Report detected language and estimated token count |

### Transports

**stdio** - spawn the server locally; it reads line-framed JSON-RPC from stdin
and writes responses to stdout, with diagnostics on stderr:

```bash
python mcp_server.py
```

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "caveman_compress",
    "arguments": {
      "text": "Your text here",
      "preset": "lite",
      "mode": "sentence"
    }
  }
}
```

**HTTP** - `POST /mcp` on the same port as the REST API (see the container's
`PORT`, `3000` by default; the Unraid template maps host port `3001`). It is
stateless: no session, no server-push stream, no authentication. Each request is
one JSON-RPC message, and the HTTP status carries the framing outcome:

| Request | Response |
|---------|----------|
| JSON-RPC request object | `200`, `Content-Type: application/json`, JSON-RPC envelope |
| Notification (object without `id`) | `202`, empty body |
| Body that is not valid JSON | `400`, JSON-RPC error `-32700`, `id` null |
| Valid JSON that is not a JSON-RPC request | `200`, JSON-RPC error `-32600` |
| `GET` or `DELETE` | `405` with `Allow: POST` |

No `Accept` or `Authorization` header is required, so plain `curl` works:

```bash
curl -sS -X POST http://localhost:3000/mcp \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18"}}'
```

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "protocolVersion": "2025-06-18",
    "capabilities": { "tools": {} },
    "serverInfo": { "name": "caveman-compression", "version": "1.0.0" }
  }
}
```

The `initialize` handler echoes the requested `protocolVersion` when the client
sends one as a string, and answers `2024-11-05` otherwise. The advertised
surface (initialize, tools/list, tools/call) is stable across protocol
revisions, so echoing the client's version lets clients that negotiate
automatically - OpenCode's `"protocol": "auto"`, for example - complete the
handshake.

Registering the HTTP transport in OpenCode:

```json
{
  "mcp": {
    "caveman": {
      "type": "remote",
      "url": "http://<UNRAID-IP>:3001/mcp",
      "enabled": true
    }
  }
}
```

`MAX_INPUT_LENGTH` (environment variable, default `4096`) caps `text` on both
transports: the MCP layer answers with an `invalid_params` error (`-32602`)
before any inference runs. Over HTTP, a body larger than the 64 KiB
transport limit is rejected earlier with `413`.

## Language Detection

Language detection uses fastText as the primary method, with a word-list
heuristic fallback (English vs French) when fastText is unavailable or the
model fails to load:

- **fastText**: Fast, accurate, 170+ languages
- **Word-list heuristic**: Last resort for unknown text (en/fr only)

When neither method can determine a language - including the word-list
heuristic finding no positive English or French evidence - the text is
returned unchanged rather than being misclassified.

## Performance

| Method | 100 words | 1000 words |
|--------|-----------|------------|
| NLP | ~100ms | ~1s |
| MLM (sentence mode) | ~10s | ~100s |
| MLM (text mode) | ~10s | ~100s |

MLM is ~100x slower than NLP due to neural network inference per word.

## Supported Languages

The MLM languages are controlled by the `LANGUAGES` build argument (default
`en,fr`). Only languages listed there are provisioned at build time and
activated at runtime (via the baked-in language manifest). Inactive languages -
including catalogue languages not listed in `LANGUAGES` and unknown codes - are
returned unchanged (no compression and no NLP fallback).

### Catalogue (LT n-gram)

The full catalogue is defined in `language_catalog.py` and maps each language
to an MLM model and a spaCy pipeline:

| Language | Model | spaCy | Default |
|----------|-------|-------|---------|
| English | roberta-base | en_core_web_sm | yes |
| French | camembert-base | fr_core_news_sm | yes |
| German | bert-base-german-cased | de_core_news_sm | no |
| Spanish | dccuchile/bert-base-spanish-wwm-cased | es_core_news_sm | no |

Enable `de`/`es` by listing them in `LANGUAGES` (e.g.
`--build-arg LANGUAGES=en,fr,de`); no `CUSTOM_MLM_MODELS` is required because
they are already in the catalogue. Turkish is not supported: spaCy ships no
Turkish pipeline, and every language needs a spaCy pipeline for tokenization
and NER.

### NLP Models (fallback)

spaCy models for 15+ languages with multilingual fallback, used when
`method=nlp` is requested for an active language or MLM is unavailable for an
active language.

## Environment Variables

`LANGUAGES` and `CUSTOM_MLM_MODELS` are **build arguments only** (see above).
They are consumed during `docker build`, and the result is recorded in the
language manifest baked into the image. They are *not* read at runtime, so a
running container's active-language set cannot be changed by setting environment
variables. The only runtime environment variable is `PORT`.

| Variable | Default | Description |
|----------|---------|-------------|
| `LANGUAGES` | `en,fr` | Languages provisioned at build time (build argument) |
| `CUSTOM_MLM_MODELS` | (empty) | JSON mapping of custom language codes to `{"model": ..., "spacy": ...}` (build argument) |
| `LANGUAGE_MANIFEST_PATH` | `/app/models/languages.json` | Location of the baked-in language manifest (local-dev override) |
| `PORT` | `3000` | HTTP server port (honored by the gunicorn bind and the health check) |
| `MAX_INPUT_LENGTH` | `4096` | Maximum accepted input length in characters, shared by the HTTP API, the MCP server and the MLM backend |

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/compress` | POST | Compress text |
| `/mcp` | POST | MCP over JSON-RPC (stateless; see [MCP Server](#mcp-server)) |

`GET`/`DELETE /mcp` answer `405` with `Allow: POST`.

## License

MIT - see [LICENSE](LICENSE). Same as upstream
[wilpel/caveman-compression](https://github.com/wilpel/caveman-compression),
whose copyright notice is retained in the file.
