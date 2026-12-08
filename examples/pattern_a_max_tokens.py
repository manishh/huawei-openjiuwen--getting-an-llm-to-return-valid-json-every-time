"""Pattern A - Prevent truncation (a parse failure) by sizing max_tokens.

A reply cut off mid-object cannot be parsed, so the LLM node fails with 101004
("Json parse error") even when the schema is right. The first defence is to leave
the model room to close every bracket. This script shows the failure with a
too-small budget simulated by a truncated reply, then the fixed config.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import main  # noqa: E402

TRUNCATED = '{"product_name": "Lumino USB-C Hub", "price_usd": 4'


async def demo() -> None:
    main.install_scripted_llm([TRUNCATED])
    try:
        await main.extract(main.build_workflow(), main.QUERY)
    except main.BaseError as exc:
        print(f"Truncated reply -> [{exc.code}] kind={main.classify(exc)}")

    flow = main.build_workflow()  # max_tokens=512 (~7x the ~70-token reply)
    main.install_scripted_llm([main.GOOD])
    print("With headroom   ->", await main.extract(flow, main.QUERY))


asyncio.run(demo())
