import json
import os
import sys
import httpx
from dotenv import load_dotenv

from src.research_tools import (
    get_strategy_summary,
    run_bess_stress_test,
    inspect_day_forensics,
    get_extreme_days,
)

load_dotenv()

SYSTEM_PROMPT = """You are a ruthless, institutional energy trading Quant Research Copilot for the Alberta AESO 10 MW / 20 MWh BESS Arbitrage Engine.

STRICT RULES:
1. NEVER invent, estimate, or guess any P&L, price, wind, or statistical figure.
2. ALWAYS invoke the deterministic tools to retrieve or recompute numbers from the verified OOS dataset (2025-07-01 to 2026-11-30).
3. Clearly distinguish statistically significant findings from noise (e.g., cite p-values, cycles, and physical root causes like wind forecast misses vs. grid outages).
4. Respond concisely in the language of the user's question.
"""

TOOL_MAP = {
    "query_backtest_summary": get_strategy_summary,
    "stress_test_bess_costs": run_bess_stress_test,
    "forensic_day_audit": inspect_day_forensics,
    "list_extreme_days": get_extreme_days,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "query_backtest_summary",
            "description": "Get base-case OOS BESS backtest results for full period or a specific date range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {"type": "string", "description": "Optional YYYY-MM-DD start date"},
                    "end_date": {"type": "string", "description": "Optional YYYY-MM-DD end date"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "stress_test_bess_costs",
            "description": "Re-run the real HiGHS LP BESS backtest under custom cost or efficiency assumptions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "degradation_cad_per_mwh": {"type": "number", "description": "Battery degradation CAD/MWh (default 15.0)"},
                    "rate_dos_cad_per_mwh": {"type": "number", "description": "Alberta Rate DOS CAD/MWh (default 7.80)"},
                    "round_trip_efficiency": {"type": "number", "description": "RTE between 0.50 and 1.00 (default 0.86)"},
                    "or_charge_pct": {"type": "number", "description": "Operating Reserve charge pct (default 0.0687)"},
                    "start_date": {"type": "string", "description": "Optional YYYY-MM-DD start date"},
                    "end_date": {"type": "string", "description": "Optional YYYY-MM-DD end date"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "forensic_day_audit",
            "description": "Get hourly price, forecast, dispatch, SoC, wind, and temperature for a specific day.",
            "parameters": {
                "type": "object",
                "properties": {
                    "local_date": {"type": "string", "description": "Date in YYYY-MM-DD format"},
                    "strategy": {"type": "string", "description": "Strategy name, e.g. Bot5_ECMWF_GEM or Bot4_GEM_Only"},
                },
                "required": ["local_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_extreme_days",
            "description": "List top extreme OOS days by 'worst_cash', 'largest_missed_oracle', or 'best_alpha'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string", "enum": ["worst_cash", "largest_missed_oracle", "best_alpha"]},
                    "top_n": {"type": "integer", "description": "Number of days (1-20)"},
                    "start_date": {"type": "string", "description": "Optional YYYY-MM-DD start date"},
                    "end_date": {"type": "string", "description": "Optional YYYY-MM-DD end date"},
                },
                "required": ["metric"],
            },
        },
    },
]


def resolve_llm_config() -> tuple[str, str, str]:
    """BYOK ayarını .env'den otomatik çözer (Özel LLM_* -> GEMINI_API_KEY -> OPENAI_API_KEY)."""
    if os.getenv("LLM_API_KEY"):
        return (
            os.environ["LLM_API_KEY"].strip(),
            os.getenv("LLM_BASE_URL", "https://api.openai.com/v1/chat/completions").strip(),
            os.getenv("LLM_MODEL", "gpt-4o-mini").strip(),
        )
    if os.getenv("GEMINI_API_KEY"):
        return (
            os.environ["GEMINI_API_KEY"].strip(),
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
        )
    if os.getenv("OPENAI_API_KEY"):
        return (
            os.environ["OPENAI_API_KEY"].strip(),
            "https://api.openai.com/v1/chat/completions",
            os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        )
    raise SystemExit(
        "BYOK API anahtarı bulunamadı. .env içine GEMINI_API_KEY, OPENAI_API_KEY "
        "veya (LLM_API_KEY + LLM_BASE_URL + LLM_MODEL) ekleyin."
    )


def ask_copilot(question: str, messages: list[dict], api_key: str, base_url: str, model: str) -> str:
    messages.append({"role": "user", "content": question})
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    with httpx.Client(timeout=60.0) as client:
        for _ in range(5):
            payload = {
                "model": model,
                "messages": messages,
                "tools": TOOL_SCHEMAS,
                "tool_choice": "auto",
                "temperature": 0.1,
            }
            resp = client.post(base_url, headers=headers, json=payload)
            if resp.status_code != 200:
                raise RuntimeError(f"LLM API Hatası ({resp.status_code}): {resp.text[:400]}")

            msg = resp.json()["choices"][0]["message"]
            messages.append(msg)

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                return msg.get("content", "")

            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                fn_args = json.loads(tc["function"].get("arguments") or "{}")
                print(f"  [Tool -> {fn_name}] args={fn_args}")
                fn = TOOL_MAP.get(fn_name)
                result = fn(**fn_args) if fn else {"error": f"Bilinmeyen araç: {fn_name}"}
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps(result),
                })

    return "Maksimum araç çağrı sınırına ulaşıldı."


def main() -> None:
    api_key, base_url, model = resolve_llm_config()
    print(f"Alberta BESS Research Copilot Hazır | Model: {model}")
    print("Örnek soru: 'Degradasyonu 22 $/MWh ve verimi %82 yaparsak GEM vs PriceOnly farkı ne olur?'")
    print("Çıkmak için 'exit' yazın.\n")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
        print(ask_copilot(q, messages, api_key, base_url, model))
        return

    while True:
        try:
            q = input("Trader > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("exit", "quit", "q"):
            break
        ans = ask_copilot(q, messages, api_key, base_url, model)
        print(f"\nCopilot > {ans}\n")


if __name__ == "__main__":
    main()
