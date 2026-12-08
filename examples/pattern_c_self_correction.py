"""Pattern C - On a contract violation, feed the validation error back once.

The 189001 message names the failing field and the expected type, which is enough
context for the model to fix that field without restarting the workflow.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import main  # noqa: E402

BAD = '{"product_name": "Lumino USB-C Hub", "price_usd": "forty-nine", "in_stock": true}'


async def demo() -> None:
    main.UserConfig.set_is_sensitive(False)
    main.install_scripted_llm([BAD, main.GOOD])  # first reply violates, retry fixes it
    flow = main.build_workflow()
    print("Recovered:", await main.extract_with_recovery(flow, main.QUERY))


asyncio.run(demo())
