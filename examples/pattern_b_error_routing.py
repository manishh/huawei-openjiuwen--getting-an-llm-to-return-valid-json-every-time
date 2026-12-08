"""Pattern B - Route each failure mode by its status code.

Failures raise BaseError carrying .code. Branching on the code lets a parse
failure, a contract violation and a transport error each get their own response.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import main  # noqa: E402

REPLIES = {
    "truncated": '{"product_name": "Hub", "price_usd": 4',
    "missing key": '{"product_name": "Hub"}',
    "wrong type": '{"product_name": "Hub", "price_usd": "forty-nine", "in_stock": true}',
}
ADVICE = {
    "parse": "raise max_tokens or simplify the schema",
    "contract": "self-correct (Pattern C) or tighten the prompt",
}


async def demo() -> None:
    main.UserConfig.set_is_sensitive(False)  # development only: show full reasons
    for label, reply in REPLIES.items():
        main.install_scripted_llm([reply])
        try:
            await main.extract(main.build_workflow(), main.QUERY)
        except main.BaseError as exc:
            kind = main.classify(exc)
            print(f"{label:12} -> [{exc.code}] {kind}: {ADVICE.get(kind, 'investigate')}")


asyncio.run(demo())
