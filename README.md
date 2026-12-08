# Reliable JSON from Any LLM with openJiuwen Agent Core

Companion code for the tutorial *Getting Reliable JSON Output from Any LLM with Agent Core*. It builds a small product-extraction workflow with the [openJiuwen Agent Core](https://github.com/openJiuwen-ai/agent-core) SDK, declares a JSON schema contract, and shows how to recover when the model breaks it.

## The idea in one paragraph

LLMs sometimes truncate a JSON object halfway, return a string where you asked for an integer, or leave out a required key. If your code trusts that output, the bug shows up much later, far from its cause. Agent Core's `LLMCompConfig` puts the schema contract (`output_config`) and the response format in one config object. The framework adds the schema to the prompt and validates the reply before any downstream node sees it. When validation fails, the status code tells you *what* broke: unparseable JSON, or valid JSON that violates the contract. That lets you recover on purpose instead of crashing. Modern LLMs rarely break JSON, but when they do, three small patterns handle it.

## How it works

```mermaid
flowchart TD
    Q["💬 Query"] --> L["🤖 LLM node<br/>schema in prompt"]
    L --> P{"🧩 Valid JSON?"}
    P -- "❌ 101004" --> F["🛑 Report it<br/>and return None"]
    P -- "✅" --> S{"📐 Matches schema?"}
    S -- "❌ 189001" --> C["🔁 Retry once<br/>with the error"]
    C --> R{"📐 Valid on retry?"}
    R -- "❌ still invalid" --> F
    R -- "✅" --> OK["🎉 Typed result"]
    S -- "✅" --> OK
```

## The three patterns

| | Pattern | What it does | Where |
|---|---|---|---|
| **A** | Truncation | Set `max_tokens` well above the reply size (512 vs ~70 tokens needed) so the object is never cut off mid-way. | `build_workflow()` |
| **B** | Diagnosis | Read the status code on the exception and branch: parse failure, contract violation, call failure, or other. | `classify()` |
| **C** | Recovery | On a contract violation, append the validation error to the query and retry **once**. A parse failure is not retried. | `extract_with_recovery()` |

## Status codes

Failures raise an exception that carries a `.code`. Checked against `openjiuwen==0.1.21` (older versions may have different error codes):

| Code | Name | Meaning |
|---|---|---|
| `101004` | `COMPONENT_LLM_EXECUTION_PROCESS_ERROR` | The reply could not be parsed as JSON (truncated, or prose mixed in). The message contains `Json parse error`. The inner `101007` (`COMPONENT_LLM_CONFIG_INVALID`) is wrapped into this code. |
| `189001` | `SCHEMA_VALIDATE_INVALID` | The reply was valid JSON but broke `output_config`: a required key is missing, or a value can't be converted to the declared type. |
| `101003` | `COMPONENT_LLM_INVOKE_CALL_FAILED` | The model call itself failed (network, auth). |

> **Good to know:** type checking is lenient. `"49"` for an `integer` field is silently converted to `49` and passes. Only values that can't be converted, like `"forty-nine"`, are rejected.

## Quick start

Requires Python 3.11, 3.12 or 3.13 (3.14 not supported).

```bash
git clone https://github.com/manishh/openjiuwen--getting-an-llm-to-return-valid-json-every-time
cd openjiuwen--getting-an-llm-to-return-valid-json-every-time
pip install -r requirements.txt
```

**Try it without an API key.** The `--offline` flag swaps the model for scripted replies, so you can watch every failure mode properly. The workflow, JSON parsing and schema validation are all still real.

```bash
python src/main.py --offline
```

```bash
== Valid reply
  result: {'product_name': 'Lumino USB-C Hub', 'price_usd': 49, 'in_stock': True}

== 1. Truncated reply (unparseable JSON)
  ! [101004] parse failure: ... Json parse error: {"product_name": "Lumino USB-C Hub", "price_usd": 4
  result: extraction failed

== 2. Missing required keys, then self-corrects
  ! [189001] contract failure: ... price_usd Field required ...
  -> self-correcting (one retry)
  result: {'product_name': 'Lumino USB-C Hub', 'price_usd': 49, 'in_stock': True}

== 3. Wrong type, retry also wrong
  ! [189001] contract failure: ... price_usd Input should be a valid integer ...
  -> self-correcting (one retry)
  ! retry failed [189001]; giving up
  result: extraction failed
```

**Run against a real AI model (default: OpenAI/gpt-4o-mini).** Put these in a `.env` file or export them:

```bash
API_KEY=your-api-key
MODEL_PROVIDER=OpenAI                    # OpenAI, or any OpenAI-compatible provider
API_BASE=https://api.openai.com/v1
MODEL_NAME=gpt-4o-mini                   # optional, defaults to gpt-4o-mini
```

```bash
python src/main.py
```

```bash
Modern LLMs rarely break JSON output, but when they do, openJiuwen handles it properly with these 3 patterns:
  A) Truncation: max_tokens headroom keeps replies from being cut off mid-object
  B) Diagnosis: the status code tells a parse failure from a schema violation
  C) Recovery: on a schema violation, the error is fed back to the model for one retry

== Live model
  result: {'product_name': 'Lumino USB-C Hub', 'price_usd': 49, 'in_stock': True}
```

A good model returns valid JSON first time, so the recovery code stays quiet. If `API_KEY` or `API_BASE` is missing, the script falls back to offline mode.

## Walkthrough of `src/main.py`

1. **Declare the contract.** `PRODUCT_SCHEMA` is the `output_config`: `product_name` (string), `price_usd` (integer), `in_stock` (boolean), all required.
2. **Build the workflow.** `build_workflow()` wires `Start → LLM → End`. The `LLMCompConfig` bundles the model connection, `max_tokens=512` (Pattern A), the prompt template, `response_format={"type": "json"}` and the schema. Call it inside a running event loop.
3. **Run it.** `extract()` calls `Runner.run_workflow(flow, {"query": ...})` and returns the validated dict, or raises an exception with a `.code`.
4. **Diagnose.** `classify()` turns the code into `parse`, `contract`, `call` or `other` (Pattern B).
5. **Recover.** `extract_with_recovery()` retries once on `contract`, with the validation error appended to the prompt (Pattern C). Everything else returns `None` so the rest of your workflow keeps running.

## Project layout

| Path | Purpose |
|---|---|
| `src/main.py` | The full demo: contract, workflow, diagnosis, recovery, offline mode |
| `examples/pattern_a_max_tokens.py` | Pattern A on its own (offline) |
| `examples/pattern_b_error_routing.py` | Pattern B on its own (offline) |
| `examples/pattern_c_self_correction.py` | Pattern C on its own (offline) |
| `tests/smoke_test.py` | Offline tests for every success and failure path |
| `pytest.ini` | Test config |
| `requirements.txt` | Pinned dependencies |
| `.github/workflows/verify.yml` | CI: plain Python 3.12, runs the tests and the offline demo |

## Tests

```bash
pytest -v
```

The tests do not need an API key or network. A scripted stand-in replaces the model, but the workflow, JSON parsing and schema validation are real, so they check how Agent Core reacts to a given reply. They cover valid replies, markdown-fenced JSON, truncation, missing keys, bad types, the lenient `"49"` conversion, and the retry logic. They can't tell you how a particular provider behaves. Run `python src/main.py` for that.

## ⚠️ Development note

`main.py` calls `UserConfig.set_is_sensitive(False)`. By default Agent Core hides failure reasons behind a generic message (for example `invoke llm failed`). Turning sensitivity off shows the full reason, which makes debugging much easier, but it also exposes internal details in error messages. **Remove it before production.**

The offline mode replaces a private method (`LLMExecutable._create_llm_instance`) to test the scripted model for various JSON error patterns. That's fine for a demo and tests, but don't copy it into production code.

---
