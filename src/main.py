"""Getting Reliable JSON Output from Any LLM with Agent Core.

Companion code for the tutorial. Repository: https://github.com/openJiuwen-ai/agent-core

Run live (needs MODEL_PROVIDER, API_KEY, API_BASE in the environment or .env):
    python src/main.py
Run offline with scripted LLM replies that trigger every failure mode:
    python src/main.py --offline
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import types
from typing import Any

# Silence the framework's very verbose logs (including import-time ones) so the
# demo output stays readable. Remove this line to see Agent Core's own logging.
logging.disable(logging.CRITICAL)

from openjiuwen.core.common.exception.codes import StatusCode
from openjiuwen.core.common.exception.errors import BaseError
from openjiuwen.core.common.security.user_config import UserConfig
from openjiuwen.core.foundation.llm import ModelClientConfig, ModelRequestConfig
from openjiuwen.core.runner.runner import Runner
from openjiuwen.core.workflow import (
    End,
    LLMComponent,
    LLMCompConfig,
    Start,
    Workflow,
    WorkflowCard,
)
from openjiuwen.core.workflow.components.llm.llm_comp import LLMExecutable

# ---------------------------------------------------------------------------
# Status codes (verified against openjiuwen 0.1.21)
# ---------------------------------------------------------------------------
# 101004 COMPONENT_LLM_EXECUTION_PROCESS_ERROR
#   The LLM node could not turn the reply into JSON ("Json parse error", e.g. a
#   truncated object). The inner 101007 COMPONENT_LLM_CONFIG_INVALID is wrapped
#   into 101004, so the message text is what tells the two apart.
# 189001 SCHEMA_VALIDATE_INVALID
#   The reply was valid JSON but broke the output_config contract (a required
#   key is missing, or a value cannot be coerced to the declared type).
# 101003 COMPONENT_LLM_INVOKE_CALL_FAILED
#   The model call itself failed (network, auth). Details are hidden unless
#   UserConfig.set_is_sensitive(False) is set.
PARSE_ERROR = StatusCode.COMPONENT_LLM_EXECUTION_PROCESS_ERROR.code  # 101004
CONTRACT_ERROR = StatusCode.SCHEMA_VALIDATE_INVALID.code  # 189001
CALL_ERROR = StatusCode.COMPONENT_LLM_INVOKE_CALL_FAILED.code  # 101003

# Mirrors the product-extraction contract below; used to show what a valid reply is.
PRODUCT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "Structured product data extracted from the user query",
    "properties": {
        "product_name": {"type": "string", "description": "The name of the product"},
        # integer, not number: 49 is valid, "forty-nine" is not.
        "price_usd": {"type": "integer", "description": "Price in US dollars as a whole number"},
        "in_stock": {"type": "boolean", "description": "Whether the item is in stock"},
    },
    "required": ["product_name", "price_usd", "in_stock"],
}


# ---------------------------------------------------------------------------
# Step 1 - Build a workflow whose LLM node carries a JSON schema contract
# ---------------------------------------------------------------------------

def build_workflow() -> Workflow:
    """Start -> LLM (schema contract) -> End.

    Must be called inside a running event loop (the graph creates asyncio futures).
    """
    # Pattern A - leave token headroom so the object is never cut off mid-way.
    # The reply is ~70 tokens; 512 leaves ample room to close every bracket.
    llm_config = LLMCompConfig(
        model_client_config=ModelClientConfig(
            client_provider=os.environ.get("MODEL_PROVIDER", "OpenAI"),
            api_key=os.environ.get("API_KEY") or "offline",
            api_base=os.environ.get("API_BASE") or "https://api.openai.com/v1",
        ),
        model_config=ModelRequestConfig(
            model=os.environ.get("MODEL_NAME", "gpt-4o-mini"),
            max_tokens=512,
            temperature=0.2,
        ),
        template_content=[
            {
                "role": "system",
                "content": "You are a product data extraction assistant. Output only valid JSON.",
            },
            {"role": "user", "content": "{{query}}"},
        ],
        # response_format asks for JSON; output_config is injected into the prompt
        # AND used to validate the parsed reply before any downstream node runs.
        response_format={"type": "json"},
        output_config=PRODUCT_SCHEMA,
    )

    flow = Workflow(
        card=WorkflowCard(
            id="product_extraction_workflow",
            name="product_extraction",
            version="1.0",
            description="Extract structured product data from a natural-language query",
            input_params={
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
    )
    flow.set_start_comp("start", Start(), inputs_schema={"query": "${query}"})
    flow.add_workflow_comp("llm", LLMComponent(llm_config), inputs_schema={"query": "${start.query}"})
    flow.set_end_comp(
        "end",
        End(),
        inputs_schema={
            "product_name": "${llm.product_name}",
            "price_usd": "${llm.price_usd}",
            "in_stock": "${llm.in_stock}",
        },
    )
    flow.add_connection("start", "llm")
    flow.add_connection("llm", "end")
    return flow


# ---------------------------------------------------------------------------
# Pattern B - Read the status code and route each failure mode
# ---------------------------------------------------------------------------

def classify(exc: BaseException) -> str:
    """Map an exception from the workflow to a failure kind: parse | contract | call | other."""
    code = getattr(exc, "code", None)
    if code == CONTRACT_ERROR:
        return "contract"
    if code == PARSE_ERROR:
        return "parse"
    if code == CALL_ERROR:
        return "call"
    return "other"


async def extract(flow: Workflow, query: str) -> dict[str, Any]:
    """Run the workflow once. Raises BaseError (with .code) on any contract failure."""
    output = await Runner.run_workflow(flow, {"query": query})
    return output.result["output"]


# ---------------------------------------------------------------------------
# Pattern C - Feed the validation error back to the model, once
# ---------------------------------------------------------------------------

async def extract_with_recovery(flow: Workflow, query: str) -> dict[str, Any] | None:
    """Return validated data, or None if the failure could not be recovered."""
    try:
        return await extract(flow, query)
    except BaseError as exc:
        kind = classify(exc)
        detail = " ".join(str(exc).split())[:240]
        print(f"  ! [{exc.code}] {kind} failure: {detail}")

        if kind != "contract":
            # parse: raise max_tokens or simplify the schema; call: check credentials/network.
            return None

    # Contract violation: the error names the failing field, so tell the model.
    retry_query = (
        f"{query}\n\nYour previous reply failed schema validation:\n{detail}\n"
        "Return corrected JSON that satisfies every declared type."
    )
    print("  -> self-correcting (one retry)")
    try:
        return await extract(flow, retry_query)
    except BaseError as exc:
        print(f"  ! retry failed [{exc.code}]; giving up")
        return None


# ---------------------------------------------------------------------------
# Offline support - a scripted stand-in for the model
# ---------------------------------------------------------------------------

def install_scripted_llm(replies: list[str]) -> None:
    """Replace the LLM node's model with one that returns `replies` in order.

    Agent Core has no public hook for injecting a fake model (a config `model_id`
    lookup fails in 0.1.21), so this overrides one private method. Demo/test only.
    """
    queue = list(replies)

    async def create_llm(self: LLMExecutable) -> Any:
        async def invoke(messages: Any) -> Any:
            return types.SimpleNamespace(content=queue.pop(0))

        return types.SimpleNamespace(invoke=invoke)

    LLMExecutable._create_llm_instance = create_llm  # type: ignore[method-assign]


QUERY = "The Lumino USB-C Hub is priced at $49 and ships within two days. It is currently in stock."
GOOD = '{"product_name": "Lumino USB-C Hub", "price_usd": 49, "in_stock": true}'

OFFLINE_SCENARIOS: list[tuple[str, list[str]]] = [
    ("Valid reply", [GOOD]),
    ("1. Truncated reply (unparseable JSON)", ['{"product_name": "Lumino USB-C Hub", "price_usd": 4']),
    ("2. Missing required keys, then self-corrects", ['{"product_name": "Lumino USB-C Hub"}', GOOD]),
    ("3. Wrong type, retry also wrong", ['{"product_name": "Hub", "price_usd": "forty-nine", "in_stock": true}'] * 2),
]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main() -> None:
    # Development only: by default Agent Core hides failure reasons behind a generic
    # message. Turning sensitivity off exposes the full reason. Never ship this.
    UserConfig.set_is_sensitive(False)

    offline = "--offline" in sys.argv or not os.environ.get("API_KEY") or not os.environ.get("API_BASE")
    if offline and "--offline" not in sys.argv:
        print("API_KEY/API_BASE not set - running offline with scripted replies.\n")

    if not offline:
        print(
            "Modern LLMs rarely break JSON output, but when they do, "
            "openJiuwen handles it properly with these 3 patterns:\n"
            "  A) Truncation: max_tokens headroom keeps replies from being cut off mid-object\n"
            "  B) Diagnosis: the status code tells a parse failure from a schema violation\n"
            "  C) Recovery: on a schema violation, the error is fed back to the model for one retry\n"
        )

    scenarios = OFFLINE_SCENARIOS if offline else [("Live model", [])]
    for title, replies in scenarios:
        print(f"== {title}")
        if offline:
            install_scripted_llm(replies)
        flow = build_workflow()
        result = await extract_with_recovery(flow, QUERY)
        print(f"  result: {result}\n" if result else "  result: extraction failed\n")


if __name__ == "__main__":
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    asyncio.run(main())
