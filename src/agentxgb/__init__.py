"""agentxgb: agent-grown semantic tagging features for XGBoost.

Phase-1 modules (W1):
- data: parquet loading, URL/timestamp parsing, event cache, aggregations
- evaluation: frozen metric definitions + paired bootstrap CIs (see docs/metrics.md)
- baselines: B0 structural / B1 seed-rule / B2b host-bag baselines

Companion packages owned by other workers (do not edit here):
- dsh_agents (W2): DeepSeek harness presets/plugins client
"""

__version__ = "0.1.0"

SEED = 42  # global model seed, pre-registered in docs/metrics.md
BOOTSTRAP_SEED = 20261220  # global bootstrap seed, pre-registered in docs/metrics.md