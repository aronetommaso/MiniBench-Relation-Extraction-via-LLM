"""Optional coverage, retrieval and evidence signals available during exploration."""

from collections import defaultdict

from evaluation.common import fingerprint

from .checkpoints import policy_feedback


class Evidence:
    def __init__(self, index, sources, config):
        self.config = config
        self.documents = {
            doc: {"title": sources[doc], "total_paragraphs": sum(len(v.get("paragraphs", [])) for v in nodes.values()),
                  "retrieved": set(), "observed": set(), "sections": set(), "last_action": None, "relevance": None}
            for doc, nodes in index.nodes_by_doc.items()
        }
        self.texts = {}
        self.acquisition = defaultdict(set)
        self.facts = {}
        self.online = None
        self.recent_progress = []
        self.total_retrieved = self.repeated_retrieved = self.empty_tools = 0

    def observe_text(self, doc_id, node, position, text, action):
        if not isinstance(text, str) or not text.strip():
            return
        self.documents[doc_id]["observed"].add((node, position))
        self.texts[(doc_id, node, position)] = text
        self.acquisition[(doc_id, node, position)].add(action)

    def observe(self, action, result):
        count = len(self.texts)
        doc_id = action["args"].get("doc_id")
        if doc_id is not None:
            self.documents[doc_id]["last_action"] = action["action"]
        if action["action"] == "SEARCH":
            for hit in result.get("results", []):
                ref = hit["ref"]
                doc = self.documents[ref["doc_id"]]
                doc["last_action"], doc["relevance"] = "SEARCH", hit.get("score")
                for position in ref["paragraph_indexes"]:
                    coordinate = (ref["node_id"], position)
                    self.total_retrieved += 1
                    self.repeated_retrieved += coordinate in doc["retrieved"]
                    doc["retrieved"].add(coordinate)
                    if len(ref["paragraph_indexes"]) == 1:
                        self.observe_text(ref["doc_id"], *coordinate, hit.get("text"), "SEARCH")
                for neighbor in hit.get("neighbors", []):
                    self.observe_text(ref["doc_id"], ref["node_id"], neighbor["paragraph_index"], neighbor.get("text"), "SEARCH")
        else:
            ref = result.get("ref", {})
            for item in result.get("paragraphs", []):
                doc = self.documents[ref["doc_id"]]
                doc["sections"].add(ref["node_id"])
                self.observe_text(ref["doc_id"], ref["node_id"], item["paragraph_index"], item.get("text"), "READ")
        self.empty_tools += not (result.get("results") or result.get("paragraphs"))
        self.recent_progress.append(len(self.texts) - count)

    def coverage(self):
        facts_by_doc = defaultdict(set)
        records_by_doc = defaultdict(set)
        for key, fact in self.facts.items():
            for ref in fact["evidence"]:
                doc_id = ref["doc_id"]
                facts_by_doc[doc_id].add(key)
                records_by_doc[doc_id].add(fact["record"])
        return {doc: {"title": item["title"], "total_paragraphs": item["total_paragraphs"],
                      "retrieved_paragraphs": len(item["retrieved"]), "observed_paragraphs": len(item["observed"]),
                      "sections_read": sorted(item["sections"]), "supported_facts": len(facts_by_doc[doc]),
                      "supported_records": len(records_by_doc[doc]), "last_action": item["last_action"],
                      "relevance": item["relevance"], "coverage": len(item["observed"]) / (item["total_paragraphs"] or 1)}
                for doc, item in self.documents.items()}

    def resources(self):
        return {"retrieved_paragraphs": self.total_retrieved, "repeated_retrieved_paragraphs": self.repeated_retrieved,
                "empty_tool_results": self.empty_tools, "new_evidence_per_action": self.recent_progress}

    def evidence_references(self):
        return [{"doc_id": doc, "node_id": node, "paragraph_index": pos, "actions": sorted(actions)}
                for (doc, node, pos), actions in sorted(self.acquisition.items())]

    def incompleteness_risk(self):
        # AOE provides the corpus for the task. Treat each nonempty supplied source as a candidate.
        eligible = {doc: item for doc, item in self.documents.items() if item["total_paragraphs"]}
        unseen = [doc for doc, item in eligible.items() if not item["observed"]]
        return {"basis": "unobserved_nonempty_supplied_documents", "candidate_documents": len(eligible),
                "unobserved_documents": unseen, "unobserved_fraction": len(unseen) / len(eligible) if eligible else None}

    def rerank(self, hits, top_k):
        if not hits:
            return []
        low, high = min(hit["score"] for hit in hits), max(hit["score"] for hit in hits)
        coverage = self.coverage()

        def score(hit):
            ref = hit["ref"]
            doc_id, node = ref["doc_id"], ref["node_id"]
            observed = self.documents[doc_id]["observed"]
            positions = ref["paragraph_indexes"]
            redundancy = sum((node, pos) in observed for pos in positions) / (len(positions) or 1)
            relevance = (hit["score"] - low) / (high - low) if high > low else 1
            return (relevance + self.config["diversity_coverage_weight"] * (1 - coverage[doc_id]["coverage"])
                    - self.config["diversity_redundancy_weight"] * redundancy)

        scored = [{**hit, "diversity_score": score(hit)} for hit in hits]
        return sorted(scored, key=lambda hit: -hit["diversity_score"])[:top_k]

    def update_facts(self, proposed):
        triggers = set()
        if not self.config["intermediate_kg"] or not isinstance(proposed, list):
            return triggers
        for fact in proposed:
            if not isinstance(fact, dict) or not all(isinstance(fact.get(key), str) and fact[key].strip()
                   for key in ("record", "column", "doc_id", "node_id", "quote")) or "value" not in fact:
                continue
            position = fact.get("paragraph_index")
            record, column = fact["record"].strip(), fact["column"].strip()
            if type(position) is not int or column not in self.config["columns"]:
                continue
            coordinate = fact["doc_id"], fact["node_id"], position
            evidence = {key: fact[key] for key in ("doc_id", "node_id", "paragraph_index", "quote")}
            supported = fact["quote"] in self.texts.get(coordinate, "")
            value = fact["value"]
            key = fingerprint([record, column, value])
            if key not in self.facts:
                if all(existing["record"] != record for existing in self.facts.values()):
                    triggers.add("new_record")
                if any(existing["record"] == record and existing["column"] == column for existing in self.facts.values()):
                    triggers.add("conflict")
                self.facts[key] = {"record": record, "column": column, "value": value, "evidence": []}
            if supported and evidence not in self.facts[key]["evidence"]:
                self.facts[key]["evidence"].append(evidence)
        if any(not fact["evidence"] for fact in self.facts.values()):
            triggers.add("unsupported")
        if len(self.recent_progress) >= 2 and not any(self.recent_progress[-2:]):
            triggers.add("stagnation")
        return triggers

    def export_facts(self):
        values = defaultdict(list)
        for fact in self.facts.values():
            values[fact["record"], fact["column"]].append(fact)
        return [{"record": record, "column": column,
                 "status": "conflict" if len(facts) > 1 else "supported" if facts[0]["evidence"] else "candidate",
                 "alternatives": facts} for (record, column), facts in sorted(values.items())]

    def supported_memory(self):
        memory = []
        for item in self.export_facts():
            supported = [fact for fact in item["alternatives"] if fact["evidence"]]
            if supported:
                memory.append({**item, "alternatives": supported, "status": "conflict" if len(supported) > 1 else "supported"})
        return memory

    def policy_context(self):
        context = {}
        if any(self.config[key] for key in ("coverage", "adaptive_stop", "intermediate_kg")):
            context["document_coverage"] = self.coverage()
            context["documentary_incompleteness_risk"] = self.incompleteness_risk()
        if self.config["intermediate_kg"]:
            context["intermediate_graph"] = self.export_facts()
        if self.config["evidence_proxies"]:
            graph = self.export_facts()
            context["evidence_risk_signals"] = {
                "unresolved": [item for item in graph if item["status"] != "supported"],
                "missing_attributes": {record: sorted(set(self.config["columns"]) - {
                    item["column"] for item in graph if item["record"] == record and item["status"] == "supported"})
                    for record in sorted({item["record"] for item in graph})},
                "recent_evidence": self.recent_progress[-3:], **self.resources(),
            }
        if self.online is not None:
            context["checkpoint_feedback"] = policy_feedback(self.online, self.config)
        return context
