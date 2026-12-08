"""Offline tests: no network or API key needed.

A scripted stand-in replaces the model, so each test feeds the real Agent Core
LLM node a chosen reply and checks which status code comes back.
"""
import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import main  # noqa: E402
from openjiuwen.core.common.exception.codes import StatusCode  # noqa: E402
from openjiuwen.core.workflow.components.llm.llm_comp import LLMExecutable  # noqa: E402

TRUNCATED = '{"product_name": "Hub", "price_usd": 4'
MISSING_KEYS = '{"product_name": "Hub"}'
WRONG_TYPE = '{"product_name": "Hub", "price_usd": "forty-nine", "in_stock": true}'
EXPECTED = {"product_name": "Lumino USB-C Hub", "price_usd": 49, "in_stock": True}


@pytest.fixture(autouse=True)
def restore_llm(monkeypatch):
    """Make sure the scripted LLM never leaks between tests."""
    monkeypatch.setattr(LLMExecutable, "_create_llm_instance", LLMExecutable._create_llm_instance)


def run(coro_fn, replies):
    """Run `coro_fn(flow)` with the model scripted to return `replies` in order."""

    async def go():
        main.install_scripted_llm(replies)
        return await coro_fn(main.build_workflow())

    return asyncio.run(go())


def failure_of(reply):
    with pytest.raises(main.BaseError) as info:
        run(lambda flow: main.extract(flow, main.QUERY), [reply])
    return info.value


def test_status_codes_match_installed_package() -> None:
    assert main.PARSE_ERROR == 101004
    assert main.CONTRACT_ERROR == 189001
    assert main.CALL_ERROR == 101003
    assert StatusCode.COMPONENT_LLM_CONFIG_INVALID.code == 101007


def test_workflow_declares_schema_contract() -> None:
    async def build():
        return main.build_workflow()

    flow = asyncio.run(build())
    assert flow.card.id == "product_extraction_workflow"
    assert main.PRODUCT_SCHEMA["required"] == ["product_name", "price_usd", "in_stock"]


def test_valid_reply_passes_through() -> None:
    assert run(lambda f: main.extract(f, main.QUERY), [main.GOOD]) == EXPECTED


def test_markdown_fenced_json_is_accepted() -> None:
    fenced = f"```json\n{main.GOOD}\n```"
    assert run(lambda f: main.extract(f, main.QUERY), [fenced]) == EXPECTED


def test_truncated_reply_is_a_parse_failure() -> None:
    exc = failure_of(TRUNCATED)
    assert exc.code == main.PARSE_ERROR
    assert main.classify(exc) == "parse"
    assert "Json parse error" in str(exc)


def test_missing_required_keys_is_a_contract_failure() -> None:
    exc = failure_of(MISSING_KEYS)
    assert exc.code == main.CONTRACT_ERROR
    assert main.classify(exc) == "contract"
    assert "price_usd" in str(exc) and "in_stock" in str(exc)


def test_uncoercible_type_is_a_contract_failure() -> None:
    exc = failure_of(WRONG_TYPE)
    assert main.classify(exc) == "contract"
    assert "price_usd" in str(exc)


def test_numeric_string_is_coerced_not_rejected() -> None:
    """Validation falls back to lax pydantic coercion, so "49" becomes 49."""
    reply = '{"product_name": "Lumino USB-C Hub", "price_usd": "49", "in_stock": true}'
    assert run(lambda f: main.extract(f, main.QUERY), [reply])["price_usd"] == 49


def test_classify_unknown_exception() -> None:
    assert main.classify(RuntimeError("boom")) == "other"


def test_self_correction_recovers_from_contract_failure() -> None:
    result = run(lambda f: main.extract_with_recovery(f, main.QUERY), [MISSING_KEYS, main.GOOD])
    assert result == EXPECTED


def test_self_correction_gives_up_after_one_retry() -> None:
    assert run(lambda f: main.extract_with_recovery(f, main.QUERY), [WRONG_TYPE, WRONG_TYPE]) is None


def test_parse_failure_is_not_retried() -> None:
    # Only one reply is scripted: a retry would pop from an empty queue and raise IndexError.
    assert run(lambda f: main.extract_with_recovery(f, main.QUERY), [TRUNCATED]) is None
