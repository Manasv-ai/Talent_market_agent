"""Run once after filling .env: confirms the Gemini and Adzuna credentials really work.

    python -m scripts.check_keys
"""
import asyncio

from langchain_core.messages import HumanMessage

from app import adzuna, llm
from app.config import get_settings
from app.schemas import ExtraTitles


async def main() -> None:
    s = get_settings()
    print(f"Gemini key set: {s.gemini_configured} | Adzuna keys set: {s.adzuna_configured}")
    try:
        out, meta = await llm.structured_call(
            ExtraTitles, [HumanMessage(content="List 2 job titles similar to 'Data Analyst'.")], task="check")
        print(f"Gemini OK via {meta['model']}: {out.titles}")
    except Exception as exc:  # noqa: BLE001
        print(f"Gemini FAILED: {exc}")
    try:
        data = await adzuna.get_client().search("gb", 1, {"title_only": "data analyst", "max_days_old": 30})
        print(f"Adzuna OK: {data.get('count')} matches; first result: {(data.get('results') or [{}])[0].get('title')}")
    except Exception as exc:  # noqa: BLE001
        print(f"Adzuna FAILED: {exc}")
    await adzuna.get_client().aclose()


asyncio.run(main())
