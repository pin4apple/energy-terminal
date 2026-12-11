import json
from mcp.server.mcpserver import MCPServer
from src.research_tools import (
    get_strategy_summary,
    run_bess_stress_test,
    inspect_day_forensics,
    get_extreme_days,
)

mcp = MCPServer("alberta-bess-quant-engine")


@mcp.tool()
def query_backtest_summary(start_date: str | None = None, end_date: str | None = None) -> str:
    """
    Returns base-case out-of-sample (Jul 2025 – Nov 2026) Alberta 10 MW / 20 MWh BESS
    backtest metrics across all weather and baseline strategies.
    Optional start_date and end_date in 'YYYY-MM-DD' format filter the period.
    """
    return json.dumps(get_strategy_summary(start_date=start_date, end_date=end_date), indent=2)


@mcp.tool()
def stress_test_bess_costs(
    degradation_cad_per_mwh: float = 15.0,
    rate_dos_cad_per_mwh: float = 7.80,
    round_trip_efficiency: float = 0.86,
    or_charge_pct: float = 0.0687,
    start_date: str | None = None,
    end_date: str | None = None,
) -> str:
    """
    Re-runs the deterministic HiGHS Linear Programming (LP) BESS backtest under custom
    degradation, Alberta Rate DOS, round-trip efficiency, or Operating Reserve cost assumptions
    on the verified look-ahead-free OOS dataset.
    """
    res = run_bess_stress_test(
        degradation_cad_per_mwh=degradation_cad_per_mwh,
        rate_dos_cad_per_mwh=rate_dos_cad_per_mwh,
        round_trip_efficiency=round_trip_efficiency,
        or_charge_pct=or_charge_pct,
        start_date=start_date,
        end_date=end_date,
    )
    return json.dumps(res, indent=2)


@mcp.tool()
def forensic_day_audit(local_date: str, strategy: str = "Bot5_ECMWF_GEM") -> str:
    """
    Inspects hourly AESO pool price, d1 forecast, BESS charge/discharge, SoC, wind error,
    and temperature for a specific date ('YYYY-MM-DD') to diagnose why a strategy won or lost.
    """
    return json.dumps(inspect_day_forensics(local_date=local_date, strategy=strategy), indent=2)


@mcp.tool()
def list_extreme_days(
    metric: str = "worst_cash",
    top_n: int = 5,
    start_date: str | None = None,
    end_date: str | None = None,
) -> str:
    """
    Returns top extreme OOS days for Bot5_ECMWF_GEM.
    metric must be one of: 'worst_cash', 'largest_missed_oracle', or 'best_alpha'.
    """
    res = get_extreme_days(metric=metric, top_n=top_n, start_date=start_date, end_date=end_date)
    return json.dumps(res, indent=2)


if __name__ == "__main__":
    mcp.run()
