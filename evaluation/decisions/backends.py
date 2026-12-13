"""Select semantic transports without changing alignment or evaluation mathematics."""

from pathlib import Path
from .client import DecisionCache, FixtureTransport
from .adapters import Correctness, equivalence


class Backend:
    def __init__(self, verifier, correctness, *, decisions):
        self.verifier_cache, self.correctness = verifier, correctness
        self.decisions = decisions

    def equivalence(self, contexts, *, threshold=.95, association=False):
        if self.decisions:
            return equivalence(contexts, self.verifier_cache, threshold=threshold, association=association)
        self.verifier_cache.compare_all(list(contexts.values()), batch_size=4)
        return {key: value for key, context in contexts.items()
                if (value := self.verifier_cache.get(context)) is not None}

    def authorize(self, verifier_budget, correctness_budget):
        for cache, budget in ((self.verifier_cache, verifier_budget), (self.correctness.cache, correctness_budget)):
            if self.decisions:
                cache.authorize(budget)
            else:
                from evaluation.aoe_study.judge import convert_cost
                cache.effective_limit = convert_cost(budget)
                old = cache.ledger.db.execute("SELECT budget FROM approvals WHERE plan=?", (cache.plan,)).fetchone()
                cache.ledger.authorize(cache.plan, max(cache.effective_limit, old[0] if old else 0), bool(old))

    def close(self):
        self.verifier_cache.close()
        self.correctness.cache.close()


class OriginalCorrectness:
    def __init__(self, cache):
        self.cache = cache

    def get(self, context):
        return self.cache.get(context)

    def compare_all(self, contexts):
        return self.cache.compare_all(contexts, batch_size=1)


def make_backend(name, root, plan, *, verifier_transport=None, correctness_transport=None, association=False):
    """Construction is offline. Responses transports must be supplied explicitly.

    Separate roots and namespaces prevent importing historical generative judgments
    as Decisions probabilities. The primary frozen campaign always uses Decisions;
    selecting Responses for an ablation requires a separate campaign plan.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if name in {"decisions", "offline_fixture"}:
        if name == "offline_fixture":
            if not isinstance(verifier_transport, FixtureTransport) or not isinstance(correctness_transport, FixtureTransport):
                raise ValueError("offline_fixture requires explicit fixture transports for both roles")
        verifier = DecisionCache(root / "verifier.sqlite3", plan, transport=verifier_transport)
        judge = DecisionCache(root / "correctness.sqlite3", plan, transport=correctness_transport)
        return Backend(verifier, Correctness(judge), decisions=True)
    if name != "responses":
        raise ValueError("backend must be responses, decisions or offline_fixture")
    from evaluation.comparison_cache import ComparisonCache, VERIFIER_PROMPT, verifier_schema, validate_equivalence
    from evaluation.final_answer_judge import make_cache
    from evaluation.aoe_semantic_posthoc.runner import SETTINGS
    namespace = "aoe-generated-association-responses-v1" if association else "aoe-generated-equivalence-v1"
    verifier = ComparisonCache(root / "verifier.sqlite3", plan, SETTINGS, namespace,
        VERIFIER_PROMPT, verifier_schema, validate_equivalence, verifier_transport)
    judge = make_cache(root / "correctness.sqlite3", plan, transport=correctness_transport)
    return Backend(verifier, OriginalCorrectness(judge), decisions=False)
