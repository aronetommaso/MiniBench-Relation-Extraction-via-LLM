"""Phase II artifacts and recovery over MiniBench's durable request ledger."""

import csv
from decimal import Decimal
import io
from threading import RLock
from time import perf_counter

from evaluation.common import canonical, strict_json
from experiments.accounting import CampaignStop, Ledger, Observer, amount, summarize_resources
from experiments.persistence import Journal, atomic, save


def load(path):
    return strict_json(path.read_bytes())


class FinalizationLedger(Ledger):
    """Protect the current instance's pending final generations during exploration."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.final_slots = set()
        self.final_reservation = Decimal(0)

    def reserve(self, kind, provider, payload, counted_input_tokens=None):
        result = super().reserve(kind, provider, payload, counted_input_tokens)
        if self.final_slots and amount(result[0]) + len(self.final_slots) * self.final_reservation > self.remaining():
            raise CampaignStop("finalization_budget_reserved", "remaining budget is reserved for pending final generations")
        return result


class SerialObserver(Observer):
    """Serialize billing mutations while allowing requests to be in flight concurrently."""

    def __init__(self, journal, ledger, run, live, lock):
        super().__init__(journal, ledger, run, live=live)
        self.lock = lock

    def admit(self, *args, **kwargs):
        with self.lock:
            if isinstance(self.ledger, FinalizationLedger):
                self.ledger.final_slots.discard(self.run["run_id"])
            return super().admit(*args, **kwargs)

    def emit(self, *args, **kwargs):
        # All trajectories publish payloads into the same content-addressed store.
        with self.lock:
            return super().emit(*args, **kwargs)

    def finish(self, *args, **kwargs):
        with self.lock:
            return super().finish(*args, **kwargs)


class RunStore:
    def __init__(self, root, manifest, ledger, secrets=()):
        self.root, self.manifest, self.ledger, self.secrets = root, manifest, ledger, secrets
        self.lock = RLock()
        self.interrupted = {}
        self.instance_deadline = None
        save(root / "manifest.json", manifest, immutable=True)
        self.recover()

    def recover(self):
        histories = list(self.histories(repair=True))
        for _, _, events in histories:
            for event, payload in events:
                if event["event_type"] == "dispatch_intended":
                    self.ledger.replay("dispatch_intended", payload)
        for _, _, events in histories:
            for event, payload in events:
                if event["event_type"] == "dispatch_outcome":
                    self.ledger.replay("dispatch_outcome", payload)
        for journal, _, events in histories:
            for event, payload in events:
                if event["event_type"] == "dispatch_intended" and payload["call_id"] not in self.ledger.outcomes:
                    outcome = self.ledger.outcome(payload["call_id"], disposition="delivery_unknown", usage=None,
                                                  reported_model=None, status="interrupted")
                    journal.emit("dispatch_outcome", outcome, phase=event["phase"], status="delivery_unknown", call_id=payload["call_id"])
                    self.ledger.replay("dispatch_outcome", outcome)
            sent = [self.ledger.outcomes[payload["call_id"]]["disposition"] for event, payload in events
                    if event["event_type"] == "dispatch_intended"]
            if any(state != "not_sent" for state in sent):
                self.interrupted[journal.run_id] = "delivery_unknown" if "delivery_unknown" in sent else "interrupted"
            elif self.manifest["config"].get("runtime_protocol") == "reliability-v1" and any(
                    event["event_type"] == "runtime_snapshot" for event, _ in events):
                self.interrupted[journal.run_id] = "interrupted"

    def histories(self, *, repair=False):
        for path in sorted((self.root / "attempts").glob("*/a0001/events.jsonl")):
            run = {"run_id": path.parent.parent.name, "dataset": "aoe", "configuration_id": self.manifest["config"]["condition"]}
            journal = Journal(self.root, run["run_id"], "a0001", self.secrets)
            yield journal, run, journal.read(repair=repair)

    def observer(self, operation):
        run = {"run_id": operation, "dataset": "aoe", "configuration_id": self.manifest["config"]["condition"]}
        journal = Journal(self.root, operation, "a0001", self.secrets)
        events = journal.read(repair=True)
        observer = SerialObserver(journal, self.ledger, run, self.manifest["live"], self.lock)
        if self.instance_deadline is not None:
            observer.instance_deadline = self.instance_deadline
        observer.calls = sum(event["event_type"] in {"generation_request", "embedding_request"} for event, _ in events)
        return observer

    def operation_events(self, operation):
        journal = Journal(self.root, operation, "a0001", self.secrets)
        return journal.read()

    def start_instance(self):
        self.instance_deadline = perf_counter() + self.ledger.limits["instance_timeout_seconds"]

    def reserve_final_slots(self, operations):
        self.ledger.final_slots.update(operations)

    def release_final_slot(self, operation):
        with self.lock:
            self.ledger.final_slots.discard(operation)

    def resources(self):
        return summarize_resources([(run, events) for _, run, events in self.histories()], self.ledger)


def annotate(path, analysis, *, suffix=""):
    save(path / f"uncertainty{suffix}.json", analysis)
    columns = ("record_id", "record_key", "column", "selected_value", "frequencies", "presence_probability",
               "row_presence_probability", "missing_frequency", "category_frequencies", "u_tot", "u_gen", "u_exploration",
               "beta", "trajectories", "samples", "matching", "v_gen", "v_tot", "v_exploration")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    for cell in analysis["cells"]:
        writer.writerow({name: canonical(value).decode() if isinstance(value, (list, dict)) else value
                         for name in columns if (value := cell.get(name)) is not None})
    atomic(path / f"annotated_table{suffix}.csv", buffer.getvalue().encode("utf-8-sig"))
