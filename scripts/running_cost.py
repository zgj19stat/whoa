"""November 2026 Bedrock running costs in USD per 1,000 evaluation tasks."""
from math import fsum


def charge(rate, counts):
    prices = (rate["input_tokens"], rate["output_tokens"], rate["cache_read_tokens"],
              rate.get("cache_write_tokens", rate.get("cache_write_tokens_30m", 0)),
              rate.get("cache_write_tokens_1h", 0))
    assert len(counts) == len(prices) and min(counts) >= 0
    return fsum(n * p for n, p in zip(counts, prices)) / 1_000_000


def metered_cost(rates, usage):
    return fsum(charge(rates[model], counts) for model, counts in usage.items())


def per_thousand(usd, calls, missing, tasks):
    assert 0 <= missing < calls and tasks > 0
    return 1000 * usd * calls / (calls - missing) / tasks
