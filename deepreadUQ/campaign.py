"""Serialize campaign arms and carry priced and unresolved costs across runs."""

from contextlib import contextmanager
from decimal import Decimal
import re

from evaluation.common import fingerprint
from experiments.accounting import amount
from experiments.persistence import Journal, save, writer_lock

from .artifacts import load


def campaign_contract(path):
    plan = load(path)
    if not isinstance(plan, dict) or set(plan) != {"campaign_id", "max_cost_usd", "arms"}:
        raise ValueError("campaign plan requires campaign_id, max_cost_usd and arms")
    names = [plan["campaign_id"], *plan["arms"]] if isinstance(plan["arms"], list) else []
    if len(names) < 2 or any(not isinstance(n, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", n)
                            or n.endswith(".") for n in names):
        raise ValueError("invalid campaign or arm identifier")
    if len(set(arm.casefold() for arm in plan["arms"])) != len(plan["arms"]):
        raise ValueError("campaign arm IDs must be unique")
    ceiling = amount(plan["max_cost_usd"])
    if not ceiling.is_finite() or ceiling <= 0:
        raise ValueError("campaign ceiling must be positive and finite")
    return plan


def committed(run):
    intents, outcomes = {}, {}
    for path in sorted((run / "attempts").glob("*/*/events.jsonl")):
        journal = Journal(run, path.parent.parent.name, path.parent.name)
        for event, payload in journal.read():
            if event["event_type"] == "dispatch_intended":
                if payload["call_id"] in intents:
                    raise ValueError("duplicate campaign dispatch intention")
                intents[payload["call_id"]] = amount(payload["reservation_usd"])
            elif event["event_type"] == "dispatch_outcome":
                if payload["call_id"] not in intents or payload["call_id"] in outcomes:
                    raise ValueError("unexpected campaign dispatch outcome")
                if payload.get("out_of_envelope"):
                    raise ValueError("another campaign arm has unsafe billing exposure")
                outcomes[payload["call_id"]] = payload["cost_usd"]
    total = Decimal(0)
    for key, hold in intents.items():
        priced = outcomes.get(key)
        charge = hold if priced is None else amount(priced)
        if not charge.is_finite() or not 0 <= charge <= hold:
            raise ValueError("another campaign arm has invalid billed usage")
        total += charge
    return total


@contextmanager
def campaign_limit(output_root, experiment_id, authorized, plan):
    """Keep the campaign writer lease for the full execution of a member arm."""
    if plan is None:
        yield authorized
        return
    if experiment_id not in plan["arms"] or authorized is None:
        raise ValueError("experiment must be a named arm with a spending limit")
    directory = output_root / ".campaigns" / plan["campaign_id"].casefold()
    with writer_lock(directory):
        save(directory / "plan.json", plan, immutable=True)
        reference = {"id": plan["campaign_id"], "sha256": fingerprint(plan)}
        total = Decimal(0)
        for arm in plan["arms"]:
            root = output_root / arm
            if (root / "manifest.json").is_file():
                if load(root / "manifest.json").get("campaign") != reference:
                    raise ValueError(f"experiment {arm} is already bound to another billing scope")
            elif (root / "attempts").exists():
                raise ValueError(f"experiment {arm} is missing its billing manifest")
            if arm != experiment_id:
                total += committed(root)
        remaining = amount(plan["max_cost_usd"]) - total
        if remaining <= 0:
            raise ValueError("the cumulative campaign spending limit is exhausted")
        yield str(min(remaining, amount(authorized)))
