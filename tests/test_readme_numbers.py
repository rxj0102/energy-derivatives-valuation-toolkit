"""The README quotes the tolling agreement value at the quick start settings; this pins it."""
from energy_toolkit.generation_asset_valuation import TollingAgreementSpec, value_tolling_agreement
from energy_toolkit.power_price_model import PowerMarketSimulator


def test_tolling_numbers_quoted_in_readme():
    scenario = PowerMarketSimulator().simulate_paths(n_years=5.0, n_paths=1000, seed=42)
    spec = TollingAgreementSpec(capacity_mw=100, heat_rate=7.5, max_starts_per_month=8, min_run_days=1)
    r = value_tolling_agreement(scenario, spec, r=0.04)
    assert round(r["mean_value"] / 1e6, 1) == 41.6
    assert round(r["std_error"] / 1e6, 2) == 0.17
    assert round(r["perfect_foresight_value"] / 1e6, 1) == 48.2
    assert round(100 * (r["perfect_foresight_value"] / r["mean_value"] - 1)) == 16
