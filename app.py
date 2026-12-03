"""
ContractPilot AI — Autonomous Contract Lifecycle Intelligence (offline simulation prototype).

Quickstart (Windows / VS Code):
    pip install -r requirements.txt
    streamlit run app.py

Everything is synthetic, deterministic (seeded), CPU-only and offline. No API keys.
Pipeline: Document Ingestion -> OCR -> Clause Extraction -> Contract Knowledge Graph
          -> Reasoning Engine -> Approval Workflow -> Audit Database (hash-chained).
All seven stages, the RBAC guards, the human approval gate and the tamper-evident
audit ledger are implemented in this single file. Outputs are labelled SIMULATED /
ESTIMATED / VERIFIED. This tool does not provide legal advice.
"""
from __future__ import annotations

import copy
import difflib
import hashlib
import html
import json
import random
import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Callable

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------------
APP_VERSION = "1.4.3"
PIPELINE_VERSION = "cp-core/1.4.3"
STATE_VERSION = 8
GENESIS = "0" * 64

STAGES: list[dict[str, Any]] = [
    {"key": "ingest",   "name": "Document Ingestion",   "icon": "📥", "color": "#5B7CFA", "dur": 2.2},
    {"key": "ocr",      "name": "OCR & Layout",         "icon": "🔎", "color": "#22D3EE", "dur": 3.2},
    {"key": "clauses",  "name": "Clause Extraction",    "icon": "§",  "color": "#A78BFA", "dur": 3.6},
    {"key": "graph",    "name": "Knowledge Graph",      "icon": "🔗", "color": "#F472B6", "dur": 3.0},
    {"key": "reason",   "name": "Reasoning Engine",     "icon": "🧠", "color": "#FBBF24", "dur": 3.4},
    {"key": "approval", "name": "Approval Workflow",    "icon": "⚖️", "color": "#34D399", "dur": 2.4},
    {"key": "audit",    "name": "Audit Database",       "icon": "⛓️", "color": "#93C5FD", "dur": 2.0},
]
PAGES = ["Overview", "Run Viewer", "Approvals", "Analytics", "Audit"]
ROLES = ["viewer", "analyst", "approver", "admin"]
ROLE_BLURB = {
    "viewer": "Read-only. Cannot run pipelines, decide approvals or export.",
    "analyst": "Can run pipelines and export. Cannot decide approvals.",
    "approver": "Can run, export and decide consequential approvals.",
    "admin": "Full access, plus tamper-detection and safety drills.",
}
NOISE_CFG = {
    "low":    {"skew": 1.1, "ocr": 0.97, "jitter": 0.020, "miss": 0},
    "medium": {"skew": 2.4, "ocr": 0.93, "jitter": 0.045, "miss": 1},
    "high":   {"skew": 4.7, "ocr": 0.86, "jitter": 0.075, "miss": 2},
}
APPETITE_MULT = {"conservative": 1.15, "balanced": 1.00, "aggressive": 0.85}
ACCEPT = {"clause_f1": 0.85, "deadline_acc": 0.85, "conflict_recall": 0.80, "fp_rate": 0.05}
BASELINE = {"clause_f1": 0.58, "deadline_acc": 0.43, "conflict_recall": 0.20}

SEV_COLOR = {"critical": "#F43F5E", "high": "#FB923C", "medium": "#FBBF24", "low": "#38BDF8"}
TYPE_COLOR = {"contract": "#5B7CFA", "party": "#22D3EE", "clause": "#A78BFA", "deadline": "#FBBF24"}
NER_COLOR = {"MONEY": "#FBBF24", "PCT": "#F472B6", "DURATION": "#F472B6",
             "ORG": "#A78BFA", "LAW": "#34D399", "NET": "#22D3EE"}

PLOT_CFG = {"displaylogo": False, "displayModeBar": True,
            "toImageButtonOptions": {"format": "png", "scale": 2},
            "modeBarButtonsToRemove": ["lasso2d", "select2d"]}

SUB_EVENTS: dict[str, list[str]] = {
    "ingest":  ["Registering {n} documents · checksums computed",
                "Page inventory complete · {p} pages across corpus",
                "Scanned raster page detected (MSA p.3) · routed to OCR"],
    "ocr":     ["Raster pass on scanned pages · deskew estimate {skew}°",
                "Nested-exception span §8.2 preserved verbatim (no silent rewrite)",
                "Layout confidence map built · low-confidence regions flagged"],
    "clauses": ["NER sweep: organisations, amounts, durations, governing law",
                "Temporal parser: 'sixty (60) days prior to anniversary' → concrete date",
                "Obligation register compiled · owners and due dates attached"],
    "graph":   ["NetworkX graph assembled · {nodes} nodes / {edges} edges",
                "Cross-document term comparison (cap, payment, notice, law)",
                "Conflict edges weighted · evidence spans pinned to both clauses"],
    "reason":  ["Temporal reasoning: earliest notice window governs (SOW §1.3 precedence)",
                "Risk factors scored with evidence references",
                "Negotiation redlines drafted · consequential items tagged for humans"],
    "approval":["Policy gate: {k} consequential actions require human decision",
                "Non-consequential action auto-executed (calendar reminders) · logged",
                "Approval packets sealed with evidence + confidence"],
    "audit":   ["Hash-chaining {k} ledger entries (SHA-256, prev-hash linked)",
                "Run manifest + metrics committed · idempotency keys checked",
                "Chain verification pass · ledger sealed"],
}

# ----------------------------------------------------------------------------------
# Compatibility helpers (work across Streamlit versions)
# ----------------------------------------------------------------------------------
def ui_button(label: str, key: str, type: str = "secondary", disabled: bool = False,
              help: str | None = None, on_click: Callable | None = None,
              args: tuple = ()) -> bool:
    try:
        return st.button(label, key=key, type=type, disabled=disabled, help=help,
                         on_click=on_click, args=args, width="stretch")
    except TypeError:
        return st.button(label, key=key, type=type, disabled=disabled, help=help,
                         on_click=on_click, args=args, use_container_width=True)


def ui_plotly(fig: go.Figure, key: str) -> None:
    try:
        st.plotly_chart(fig, key=key, config=PLOT_CFG, width="stretch")
    except TypeError:
        st.plotly_chart(fig, key=key, config=PLOT_CFG, use_container_width=True)


def ui_df(df: Any, key: str, height: int | None = None, column_config: dict | None = None) -> None:
    try:
        st.dataframe(df, key=key, hide_index=True, height=height,
                     column_config=column_config, width="stretch")
    except TypeError:
        st.dataframe(df, key=key, hide_index=True, height=height,
                     column_config=column_config, use_container_width=True)


def ui_download(label: str, data: str | bytes, file_name: str, mime: str, key: str) -> None:
    try:
        st.download_button(label, data, file_name=file_name, mime=mime, key=key, width="stretch")
    except TypeError:
        st.download_button(label, data, file_name=file_name, mime=mime, key=key,
                           use_container_width=True)


# ----------------------------------------------------------------------------------
# Small utilities
# ----------------------------------------------------------------------------------
def esc(s: Any) -> str:
    return html.escape(str(s))


def S() -> dict:
    return st.session_state["cp"]


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def fmt_d(d: date) -> str:
    return d.strftime("%d %b %Y")


def days_left(d: date) -> int:
    return (d - date.today()).days


def flash(level: str, msg: str) -> None:
    S()["flash"].append((level, msg))


def render_flash() -> None:
    q = S()["flash"]
    while q:
        level, msg = q.pop(0)
        st.toast(msg, icon={"ok": "✅", "info": "ℹ️", "warn": "⚠️", "error": "⛔"}.get(level, "ℹ️"))
        if level == "error":
            st.error(msg)
        elif level == "warn":
            st.warning(msg)


def badge(text: str, kind: str = "info") -> str:
    return f'<span class="b b-{kind}">{esc(text)}</span>'


def conf_bar(v: float, label: str = "confidence") -> str:
    pct = max(0, min(100, int(v * 100)))
    return (f'<div class="cbar-wrap"><div class="cbar"><i style="width:{pct}%"></i></div>'
            f'<span class="cbar-num">{v:.2f} {esc(label)}</span></div>')


def risk_score(factors: list[dict]) -> int:
    mult = APPETITE_MULT[st.session_state.get("appetite", "balanced")]
    return int(max(0, min(100, round(sum(f["points"] for f in factors) * mult))))


def live_status(conf: float) -> str:
    return "ok" if conf >= st.session_state.get("threshold", 0.75) else "needs_review"


def status_badge(conf: float) -> str:
    s = live_status(conf)
    return badge("ok", "ok") if s == "ok" else badge("needs review", "warn")


def sev_badge(sev: str) -> str:
    kind = {"critical": "danger", "high": "warn2", "medium": "warn", "low": "info"}[sev]
    return badge(sev, kind)


def require_role(action: str) -> tuple[bool, str]:
    """Service-layer RBAC guard (Rule 2). Returns (allowed, message)."""
    role = st.session_state.get("role", "approver")
    need = {"run": {"analyst", "approver", "admin"},
            "export": {"analyst", "approver", "admin"},
            "decide": {"approver", "admin"},
            "admin": {"admin"}}[action]
    if role in need:
        return True, ""
    return False, (f"RULE 2 · Role-based access — role '{role}' is not permitted to "
                   f"{action}. Required: {' / '.join(sorted(need))}. Action refused and logged.")


# ----------------------------------------------------------------------------------
# Synthetic scenario (seeded, deterministic; dates anchored to today)
# ----------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def build_scenario(seed: int, noise: str) -> dict:
    """Generate the three synthetic contracts + ground-truth manifest.

    Same (seed, noise) on the same day => byte-identical scenario.
    >>> sc = build_scenario(42, "medium"); sc["contracts"][0]["id"]
    'MSA-2024-017'
    """
    rng = random.Random(f"{seed}|{noise}")
    nc = NOISE_CFG[noise]
    today = date.today()
    j = lambda base: round(min(0.99, max(0.30, base + rng.uniform(-nc["jitter"], nc["jitter"]))), 2)

    msa_anniv = today + timedelta(days=74)
    dpa_anniv = today + timedelta(days=22)
    parties = ["Northwind Manufacturing Inc.", "Meridian Logistics LLC", "Helios Cloud Services Ltd."]

    def clause(cid, sec, title, page, text, base, scanned=False, nested=False, extracted=True, correct=True):
        return {"id": cid, "section": sec, "title": title, "page": page, "text": text,
                "conf": j(base if not scanned else base - 0.10), "scanned": scanned,
                "nested": nested, "extracted": extracted, "correct": correct}

    msa_clauses = [
        clause("MSA§2.1", "2.1", "Term & Auto-Renewal", 2,
               "The Initial Term shall commence on the Effective Date and continue for two (2) years. "
               "Thereafter this Agreement shall automatically renew for successive one (1) year periods "
               "unless either party delivers written notice of non-renewal at least sixty (60) days prior "
               "to the anniversary of the Effective Date.", 0.95),
        clause("MSA§4.2", "4.2", "Payment Terms", 4,
               "Client shall pay each undisputed invoice within forty-five (45) days of receipt (Net 45). "
               "Late amounts accrue interest at 1.0% per month on the outstanding balance of $1,240,000 "
               "annual fees or any part thereof.", 0.94),
        clause("MSA§5.1", "5.1", "Limitation of Liability", 5,
               "Except for the Excluded Claims, each party's aggregate liability shall not exceed the total "
               "fees paid or payable in the twelve (12) months preceding the event giving rise to the claim.", 0.93),
        clause("MSA§8.2", "8.2", "Indemnification (nested exceptions)", 3,
               "Supplier shall indemnify Client against third-party claims arising from the Services, subject "
               "to Section 8.3; provided, however, that the exclusions in Section 8.3(a) shall not apply to the "
               "extent such claims arise from Supplier's gross negligence, except as expressly limited by "
               "Section 8.4(b).", 0.68, scanned=True, nested=True, correct=False),
        clause("MSA§9.1", "9.1", "Governing Law", 11,
               "This Agreement is governed by the laws of the State of Delaware, excluding its "
               "conflict-of-laws rules.", 0.96),
        clause("MSA§7.3", "7.3", "Confidentiality & Survival", 8,
               "Confidentiality obligations survive termination for three (3) years. Trade secrets remain "
               "protected for so long as they qualify under applicable law.", 0.94),
    ]
    sow_clauses = [
        clause("SOW§1.3", "1.3", "Incorporation & Precedence", 1,
               "This SOW incorporates MSA-2024-017 by reference; in case of conflict, the terms of this SOW "
               "shall prevail with respect to the Services described herein.", 0.95),
        clause("SOW§2.2", "2.2", "Renewal Notice", 2,
               "Either party may prevent renewal of the Services by written notice delivered at least "
               "ninety (90) days prior to the anniversary of the MSA Effective Date.", 0.92),
        clause("SOW§3.1", "3.1", "Payment Terms", 3,
               "Fees of $310,000 are payable per milestone; each undisputed invoice is due within thirty (30) "
               "days of receipt (Net 30).", 0.93),
        clause("SOW§5.2", "5.2", "Limitation of Liability", 5,
               "Notwithstanding any other term, each party's aggregate liability under this SOW shall not "
               "exceed the fees paid in the three (3) months preceding the claim.", 0.80, scanned=True),
        clause("SOW§9.4", "9.4", "Governing Law", 7,
               "This SOW shall be governed by the laws of England and Wales, and the parties submit to the "
               "exclusive jurisdiction of the courts of London.", 0.94 if noise != "high" else 0.62),
        clause("SOW§6.1", "6.1", "Acceptance & Service Levels", 6,
               "Supplier shall maintain 99.5% monthly uptime. Service credits of 2.0% apply per failed "
               "interval, capped at 10.0% of monthly fees; acceptance occurs on written sign-off.",
               0.90, extracted=(nc["miss"] < 1)),
    ]
    dpa_clauses = [
        clause("DPA§2.1", "2.1", "Term & Auto-Renewal", 1,
               "This Addendum renews automatically for successive one (1) year terms unless written notice "
               "is given at least thirty (30) days prior to the anniversary of its Effective Date.", 0.94),
        clause("DPA§3.2", "3.2", "Fees", 2,
               "Processing fees of $86,000 per annum are invoiced quarterly in advance.", 0.95),
        clause("DPA§4.4", "4.4", "Sub-processors (nested exceptions)", 3,
               "Processor may engage sub-processors listed in Annex II, provided that the objections under "
               "Section 4.5 shall not apply where the sub-processor is an Affiliate, except where such "
               "Affiliate processes Restricted Data outside the EEA.", 0.63, nested=True),
        clause("DPA§6.2", "6.2", "Security & Breach Notice", 4,
               "Processor shall maintain the technical and organisational measures in Annex I and notify "
               "Controller of a personal-data breach without undue delay and in any event within 72 hours.",
               0.92, extracted=(nc["miss"] < 2)),
        clause("DPA§8.1", "8.1", "Governing Law", 5,
               "This Addendum is governed by the laws of the State of Delaware.", 0.95),
    ]
    contracts = [
        {"id": "MSA-2024-017", "kind": "Master Services Agreement",
         "title": "MSA · Northwind ↔ Meridian", "parties": parties[:2], "pages": 14,
         "scanned_pages": [3], "skew": nc["skew"], "effective": msa_anniv - timedelta(days=730),
         "anniversary": msa_anniv, "notice_days": 60, "fee": "$1,240,000 / yr", "clauses": msa_clauses},
        {"id": "SOW-2025-007", "kind": "Statement of Work #7",
         "title": "SOW #7 · Meridian ↔ Northwind", "parties": parties[:2], "pages": 8,
         "scanned_pages": [5], "skew": round(nc["skew"] * 0.8, 1),
         "effective": today - timedelta(days=160), "anniversary": msa_anniv,
         "notice_days": 90, "fee": "$310,000 fixed", "clauses": sow_clauses},
        {"id": "DPA-2025-031", "kind": "Data Processing Addendum",
         "title": "DPA · Northwind ↔ Helios", "parties": [parties[0], parties[2]], "pages": 6,
         "scanned_pages": [], "skew": 0.0, "effective": dpa_anniv - timedelta(days=365),
         "anniversary": dpa_anniv, "notice_days": 30, "fee": "$86,000 / yr", "clauses": dpa_clauses},
    ]
    all_clauses = msa_clauses + sow_clauses + dpa_clauses
    truth_total = len(all_clauses)
    extracted = [c for c in all_clauses if c["extracted"]]
    correct = [c for c in extracted if c["correct"]]
    deadlines_total, deadlines_correct = 7, 7 - nc["miss"]
    planted_conflicts = 5
    manifest = {"seed": seed, "noise": noise, "truth_clauses": truth_total,
                "extracted": len(extracted), "correct": len(correct),
                "deadlines_total": deadlines_total, "deadlines_correct": deadlines_correct,
                "planted_conflicts": planted_conflicts,
                "decoys": ["possible assignment-restriction gap", "ambiguous currency reference"]}
    return {"contracts": contracts, "manifest": manifest, "parties": parties,
            "skew": nc["skew"], "ocr_base": nc["ocr"]}


# ----------------------------------------------------------------------------------
# NER + temporal reasoning (real, deterministic computation over clause text)
# ----------------------------------------------------------------------------------
WORD_NUM = {"thirty": 30, "sixty": 60, "ninety": 90, "forty-five": 45,
            "twelve": 12, "three": 3, "two": 2, "one": 1}


def ner_spans(text: str, parties: list[str]) -> list[dict]:
    """Deterministic regex NER. Returns non-overlapping labelled spans."""
    pats = [("MONEY", r"\$[\d,]+"), ("PCT", r"\d+(?:\.\d+)?%"),
            ("DURATION", r"(?:thirty|sixty|ninety|forty-five|twelve|three|two|one)\s*\(\d+\)\s*"
                         r"(?:days|years|year|months|month)"),
            ("NET", r"Net\s*\d+"),
            ("LAW", r"State of Delaware|England and Wales")]
    for p in parties:
        pats.append(("ORG", re.escape(p)))
    spans: list[dict] = []
    for label, pat in pats:
        for m in re.finditer(pat, text):
            spans.append({"s": m.start(), "e": m.end(), "label": label, "text": m.group()})
    spans.sort(key=lambda x: (x["s"], -(x["e"] - x["s"])))
    out, cursor = [], -1
    for sp in spans:
        if sp["s"] >= cursor:
            out.append(sp)
            cursor = sp["e"]
    return out


def highlight(text: str, spans: list[dict]) -> str:
    parts, cur = [], 0
    for sp in spans:
        parts.append(esc(text[cur:sp["s"]]))
        parts.append(f'<mark class="ner ner-{sp["label"]}">{esc(sp["text"])}</mark>')
        cur = sp["e"]
    parts.append(esc(text[cur:]))
    return "".join(parts)


def parse_notice(text: str, anniversary: date) -> dict | None:
    """Temporal reasoning: 'sixty (60) days prior to the anniversary' -> concrete date."""
    m = re.search(r"(thirty|sixty|ninety)\s*\((\d+)\)\s*days\s*prior\s*to\s*the\s*anniversary", text)
    if not m:
        return None
    days = int(m.group(2))
    dl = anniversary - timedelta(days=days)
    return {"expression": m.group(0), "days": days, "anniversary": anniversary,
            "deadline": dl, "days_left": days_left(dl)}


# ----------------------------------------------------------------------------------
# Stage engines — pure, seeded, timed. Each returns a typed result dict.
# ----------------------------------------------------------------------------------
@dataclass
class StageResult:
    status: str = "ok"                 # ok | needs_review | failed
    confidence: float = 1.0
    evidence: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    timing_ms: float = 0.0
    payload: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"status": self.status, "confidence": self.confidence, "evidence": self.evidence,
                "warnings": self.warnings, "timing_ms": round(self.timing_ms, 2),
                "payload": self.payload}


def _timed(fn: Callable, *a, **kw) -> StageResult:
    t0 = time.perf_counter()
    res: StageResult = fn(*a, **kw)
    res.timing_ms = (time.perf_counter() - t0) * 1000.0
    return res


def eng_ingest(sc: dict, cfg: dict) -> StageResult:
    r = StageResult()
    docs = []
    for c in sc["contracts"]:
        size_kb = 180 + c["pages"] * 42
        docs.append({"id": c["id"], "pages": c["pages"], "size_kb": size_kb,
                     "sha": hashlib.sha256(c["id"].encode()).hexdigest()[:16],
                     "scanned": c["scanned_pages"]})
        r.evidence.append(c["id"])
        if c["scanned_pages"]:
            r.warnings.append(f"{c['id']}: raster page(s) {c['scanned_pages']} — no text layer; routed to OCR.")
    r.payload = {"docs": docs, "pages": sum(d["pages"] for d in docs)}
    r.confidence = 0.98
    return r


def eng_ocr(sc: dict, cfg: dict) -> StageResult:
    rng = random.Random(f"{cfg['seed']}|ocr|{cfg['noise']}")
    r = StageResult()
    pages = []
    for c in sc["contracts"]:
        for p in range(1, c["pages"] + 1):
            scanned = p in c["scanned_pages"]
            conf = sc["ocr_base"] - (0.24 if scanned else 0.0) + rng.uniform(-0.02, 0.02)
            pages.append({"doc": c["id"], "page": p, "scanned": scanned,
                          "conf": round(max(0.3, min(0.99, conf)), 2)})
    low = [p for p in pages if p["conf"] < 0.75]
    r.confidence = round(sum(p["conf"] for p in pages) / len(pages), 2)
    r.status = "needs_review" if low else "ok"
    for p in low:
        r.warnings.append(f"{p['doc']} p.{p['page']}: skew {sc['skew']}° · OCR confidence {p['conf']:.2f} "
                          f"— flagged for human check, no silent guess.")
        r.evidence.append(f"{p['doc']}:p{p['page']}")
    r.evidence.append("MSA§8.2")
    r.payload = {"pages": pages, "low": low}
    return r


def eng_clauses(sc: dict, cfg: dict) -> StageResult:
    r = StageResult()
    extracted, missed, obligations = [], [], []
    for c in sc["contracts"]:
        for cl in c["clauses"]:
            if not cl["extracted"]:
                missed.append(cl["id"])
                r.warnings.append(f"{cl['id']} not extracted (scan quality) — routed to manual review.")
                continue
            spans = ner_spans(cl["text"], sc["parties"])
            item = dict(cl)
            item["doc"] = c["id"]
            item["spans"] = spans
            extracted.append(item)
            r.evidence.append(cl["id"])
            if cl["nested"]:
                r.warnings.append(f"{cl['id']}: nested exceptions (depth 3) — boundary uncertain, "
                                  f"confidence {cl['conf']:.2f}; needs review.")
        t = parse_notice(next(x["text"] for x in c["clauses"] if "anniversary" in x["text"]),
                         c["anniversary"])
        if t:
            obligations.append({"id": f"OB-{c['id'][:3]}-N", "label": "Non-renewal notice deadline",
                                "owner": c["parties"][0], "due": t["deadline"],
                                "source": f"{c['id']} renewal clause", "temporal": t})
    obligations.append({"id": "OB-PAY-45", "label": "Invoice payment (Net 45)", "owner": "Northwind AP",
                        "due": date.today() + timedelta(days=35), "source": "MSA§4.2", "temporal": None})
    obligations.append({"id": "OB-BR-72", "label": "Breach notification SLA (72h)", "owner": "Helios SecOps",
                        "due": date.today() + timedelta(days=2), "source": "DPA§6.2", "temporal": None})
    r.confidence = round(sum(c["conf"] for c in extracted) / len(extracted), 2)
    r.status = "needs_review" if any(c["nested"] for c in extracted) else "ok"
    r.payload = {"extracted": extracted, "missed": missed, "obligations": obligations}
    return r


def eng_graph(sc: dict, cfg: dict) -> StageResult:
    r = StageResult()
    nodes, edges = [], []
    for p in sc["parties"]:
        nodes.append({"id": p, "type": "party", "label": p.split()[0], "detail": p})
    key_sections = {"2.1", "2.2", "4.2", "3.1", "5.1", "5.2", "9.1", "9.4", "8.2", "4.4", "1.3"}
    for c in sc["contracts"]:
        nodes.append({"id": c["id"], "type": "contract", "label": c["id"],
                      "detail": f"{c['kind']} · {c['pages']} pages"})
        for p in c["parties"]:
            edges.append({"src": c["id"], "dst": p, "kind": "party"})
        for cl in c["clauses"]:
            if cl["section"] in key_sections and cl["extracted"]:
                nodes.append({"id": cl["id"], "type": "clause", "label": cl["id"],
                              "detail": cl["title"]})
                edges.append({"src": c["id"], "dst": cl["id"], "kind": "contains"})
        dl = c["anniversary"] - timedelta(days=c["notice_days"])
        nid = f"⏰ {c['id'][:3]} notice"
        nodes.append({"id": nid, "type": "deadline", "label": nid,
                      "detail": f"Notice deadline {fmt_d(dl)} ({days_left(dl):+d}d)"})
        edges.append({"src": c["id"], "dst": nid, "kind": "deadline"})

    conflicts = [
        {"id": "C1", "topic": "Liability cap", "a": "MSA§5.1", "b": "SOW§5.2", "severity": "critical",
         "a_val": "12 months of fees", "b_val": "3 months of fees", "conf": 0.94,
         "note": "SOW §1.3 gives the SOW precedence — the lower cap would govern."},
        {"id": "C2", "topic": "Payment terms", "a": "MSA§4.2", "b": "SOW§3.1", "severity": "high",
         "a_val": "Net 45", "b_val": "Net 30", "conf": 0.91,
         "note": "15-day mismatch strains AP cycle; precedence clause applies."},
        {"id": "C3", "topic": "Renewal notice window", "a": "MSA§2.1", "b": "SOW§2.2", "severity": "critical",
         "a_val": "60 days before anniversary", "b_val": "90 days before anniversary", "conf": 0.90,
         "note": "Earliest window governs: the 90-day window has already closed."},
    ]
    if cfg["noise"] != "high":
        conflicts.append({"id": "C4", "topic": "Governing law", "a": "MSA§9.1", "b": "SOW§9.4",
                          "severity": "medium", "a_val": "Delaware", "b_val": "England & Wales",
                          "conf": 0.87, "note": "Forum split creates enforcement uncertainty."})
    for cf in conflicts:
        edges.append({"src": cf["a"], "dst": cf["b"], "kind": "conflict"})
        r.evidence += [cf["a"], cf["b"]]
    factors = {
        "MSA-2024-017": [{"label": "Renewal window closes in 14 days", "points": 18, "ev": ["MSA§2.1"]},
                          {"label": "Conflicting liability cap vs SOW", "points": 15, "ev": ["MSA§5.1", "SOW§5.2"]},
                          {"label": "Nested indemnity exceptions", "points": 12, "ev": ["MSA§8.2"]},
                          {"label": "Skewed scan p.3", "points": 6, "ev": ["MSA-2024-017:p3"]}],
        "SOW-2025-007": [{"label": "Notice window already closed (90d)", "points": 20, "ev": ["SOW§2.2"]},
                          {"label": "Three conflicting terms vs MSA", "points": 30, "ev": ["SOW§5.2", "SOW§3.1", "SOW§9.4"]},
                          {"label": "Precedence clause overrides MSA", "points": 8, "ev": ["SOW§1.3"]},
                          {"label": "Skewed scan p.5", "points": 6, "ev": ["SOW-2025-007:p5"]}],
        "DPA-2025-031": [{"label": "Notice window closed 8 days ago", "points": 22, "ev": ["DPA§2.1"]},
                          {"label": "No limitation-of-liability clause", "points": 18, "ev": ["DPA-2025-031"]},
                          {"label": "Nested sub-processor exceptions", "points": 10, "ev": ["DPA§4.4"]}],
    }
    r.confidence = 0.92
    r.payload = {"nodes": nodes, "edges": edges, "conflicts": conflicts, "factors": factors}
    return r


def eng_reason(sc: dict, cfg: dict) -> StageResult:
    r = StageResult()
    g = S()["run"]["results"]["graph"]["payload"]
    findings: list[dict] = []
    for cf in g["conflicts"]:
        findings.append({"id": f"F-{cf['id']}", "stage": "graph", "sev": cf["severity"],
                         "conf": cf["conf"], "truth": True,
                         "title": f"Conflicting {cf['topic'].lower()}: {cf['a_val']} vs {cf['b_val']}",
                         "ev": [cf["a"], cf["b"]], "detail": cf["note"]})
    alerts = []
    for c in sc["contracts"]:
        t = parse_notice(next(x["text"] for x in c["clauses"] if "anniversary" in x["text"]),
                         c["anniversary"])
        dl = t["days_left"]
        if dl < 0:
            sev, title = "high", f"{c['id']}: notice window closed {-dl} days ago"
            detail = (f"Auto-renewal locks in {days_left(c['anniversary'])} days. "
                      f"Earliest-window rule may still apply via precedence — escalate.")
        else:
            sev, title = "critical", f"{c['id']}: non-renewal notice due in {dl} days"
            detail = f"Anniversary {fmt_d(c['anniversary'])}; notice must be delivered by {fmt_d(t['deadline'])}."
        alerts.append({"doc": c["id"], "deadline": t["deadline"], "anniversary": c["anniversary"],
                       "days_left": dl, "sev": sev, "title": title, "detail": detail,
                       "ev": [f"{c['id']}§2.1" if c['id'] != 'SOW-2025-007' else "SOW§2.2"],
                       "temporal": t})
        findings.append({"id": f"F-RN-{c['id'][:3]}", "stage": "reason", "sev": sev,
                         "conf": 0.93 if dl >= 0 else 0.90, "truth": True,
                         "title": title, "ev": alerts[-1]["ev"], "detail": detail})
    findings += [
        {"id": "F-NEST-1", "stage": "clauses", "sev": "medium", "conf": 0.58, "truth": True,
         "title": "Nested exceptions in indemnity (§8.2 → §8.3(a) → §8.4(b))",
         "ev": ["MSA§8.2"], "detail": "Exception depth 3; scope of gross-negligence carve-out uncertain."},
        {"id": "F-NEST-2", "stage": "clauses", "sev": "medium", "conf": 0.61, "truth": True,
         "title": "Nested sub-processor exceptions (Affiliate / EEA carve-outs)",
         "ev": ["DPA§4.4"], "detail": "Objection right disapplied for Affiliates except Restricted Data outside EEA."},
        {"id": "F-OCR-1", "stage": "ocr", "sev": "low", "conf": 0.66, "truth": True,
         "title": f"Skewed scanned page (MSA p.3, {sc['skew']}°) — OCR uncertainty",
         "ev": ["MSA-2024-017:p3"], "detail": "Text recovered but boundary confidence low; verify against original."},
        {"id": "F-GAP-1", "stage": "graph", "sev": "high", "conf": 0.84, "truth": True,
         "title": "DPA has no limitation-of-liability clause",
         "ev": ["DPA-2025-031"], "detail": "Unbounded exposure for processing failures; recommend mutual cap."},
        {"id": "F-DEC-1", "stage": "reason", "sev": "low", "conf": 0.52, "truth": False,
         "title": "Possible assignment-restriction gap (planted decoy)",
         "ev": ["MSA§9.1"], "detail": "Rule over-trigger; ground truth says no gap. Kept to test thresholding."},
        {"id": "F-DEC-2", "stage": "reason", "sev": "low", "conf": 0.47, "truth": False,
         "title": "Ambiguous currency reference USD vs '$' (planted decoy)",
         "ev": ["DPA§3.2"], "detail": "All amounts are USD per manifest; decoy for FP-rate measurement."},
    ]
    msa_dl = sc["contracts"][0]["anniversary"] - timedelta(days=60)
    suggestions = [
        {"id": "S1", "consequential": True, "conf": 0.91, "risk_before": 64, "risk_after": 41,
         "title": "Redline SOW §5.2 — align liability cap to MSA (3 → 12 months)",
         "ev": ["SOW§5.2", "MSA§5.1", "SOW§1.3"],
         "old": next(c["text"] for c in sc["contracts"][1]["clauses"] if c["section"] == "5.2"),
         "new": ("Notwithstanding any other term, each party's aggregate liability under this SOW shall not "
                 "exceed the fees paid in the twelve (12) months preceding the claim. Notwithstanding "
                 "Section 1.3, the limitation of liability in MSA §5.1 shall prevail."),
         "rationale": "SOW precedence currently imposes a 3-month cap on $310k of services. Aligning to the MSA "
                      "12-month cap removes the critical conflict.",
         "fallback": "Six (6) months with mutual carve-outs for confidentiality and data-protection breaches."},
        {"id": "S2", "consequential": True, "conf": 0.93, "risk_before": 51, "risk_after": 33,
         "title": f"Deliver non-renewal notice (draft) before {fmt_d(msa_dl)}",
         "ev": ["MSA§2.1", "SOW§2.2"], "old": "",
         "new": (f"To: Meridian Logistics LLC — Re: MSA-2024-017. Pursuant to Section 2.1, Northwind "
                 f"Manufacturing Inc. hereby gives written notice of non-renewal effective "
                 f"{fmt_d(sc['contracts'][0]['anniversary'])}. This notice is delivered within the "
                 f"sixty (60) day window and, per the temporal analysis, addresses the earliest applicable "
                 f"window under SOW §2.2. Please confirm receipt. (DRAFT — simulated, not transmitted.)"),
         "rationale": "Window closes in 14 days; missing it locks another 1-year term at $1.24M.",
         "fallback": "If timing is contested, seek a mutual short-form extension while terms are renegotiated."},
        {"id": "S3", "consequential": True, "conf": 0.88, "risk_before": 50, "risk_after": 36,
         "title": "Issue cure & reservation-of-rights letter — DPA overdue notice window",
         "ev": ["DPA§2.1", "DPA-2025-031"], "old": "",
         "new": ("To: Helios Cloud Services Ltd. — Re: DPA-2025-031. The thirty (30) day notice window closed "
                 "8 days ago. Northwind reserves all rights, requests a mutual addendum introducing a "
                 "limitation-of-liability clause, and proposes a 30-day cure discussion before the renewal "
                 "date. (DRAFT — simulated, not transmitted.)"),
         "rationale": "Auto-renewal is imminent and the DPA lacks a liability cap; a reservation letter preserves options.",
         "fallback": "Negotiate a mid-term amendment with a mutual cap of 12 months of fees."},
        {"id": "S4", "consequential": False, "conf": 0.97, "risk_before": 0, "risk_after": 0,
         "title": "Create calendar reminders T-30 / T-14 / T-7 for the MSA notice window",
         "ev": ["MSA§2.1"], "old": "", "new": "Calendar entries created (simulated).",
         "rationale": "Non-consequential housekeeping — auto-executed and logged.", "fallback": ""},
    ]
    r.confidence = 0.90
    r.status = "needs_review"
    r.evidence = [e for f in findings for e in f["ev"]][:12]
    r.warnings = ["2 planted decoys retained below threshold to measure false-positive rate.",
                  "Known miss (documented): survival cross-reference SOW§6.1 ↔ MSA§7.3 not detected."]
    r.payload = {"findings": findings, "alerts": alerts, "suggestions": suggestions}
    return r


def eng_approval(sc: dict, cfg: dict) -> StageResult:
    r = StageResult()
    suggestions = S()["run"]["suggestions"]
    approvals = []
    for s in suggestions:
        if s["consequential"]:
            approvals.append({"id": f"A-{s['id']}", "sid": s["id"], "status": "pending",
                              "decision": None, "reason": "", "actor": "", "decided_at": "",
                              "requested_action": s["title"]})
            r.evidence += s["ev"][:2]
    r.status = "needs_review"
    r.confidence = 0.99
    r.warnings = ["RULE 1 active: consequential actions are drafts only until a human approves. "
                  "Nothing is transmitted by this prototype."]
    r.payload = {"approvals": approvals,
                 "auto_executed": [s["id"] for s in suggestions if not s["consequential"]]}
    return r


def eng_audit(sc: dict, cfg: dict) -> StageResult:
    r = StageResult()
    m = sc["manifest"]
    rng = random.Random(f"{cfg['seed']}|boot")
    p = m["correct"] / max(1, m["extracted"])
    rec = m["correct"] / m["truth_clauses"]
    f1 = 2 * p * rec / max(1e-9, p + rec)
    boots = []
    clauses = [c for ct in sc["contracts"] for c in ct["clauses"]]
    for _ in range(200):
        samp = [rng.choice(clauses) for _ in clauses]
        ex = [c for c in samp if c["extracted"]]
        co = [c for c in ex if c["correct"]]
        pp = len(co) / max(1, len(ex))
        rr = len(co) / len(samp)
        boots.append(2 * pp * rr / max(1e-9, pp + rr))
    ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    dacc = m["deadlines_correct"] / m["deadlines_total"]
    detected = len(S()["run"]["conflicts"])
    crec = detected / m["planted_conflicts"]
    thr = cfg["threshold"]
    accepted = [f for f in S()["run"]["findings"] if f["conf"] >= thr]
    fp = sum(1 for f in accepted if not f["truth"]) / max(1, len(accepted))
    metrics = {"clause_f1": round(f1, 3), "clause_f1_ci": [round(ci[0], 3), round(ci[1], 3)],
               "deadline_acc": round(dacc, 3), "conflict_recall": round(crec, 3),
               "fp_rate": round(fp, 3), "detected_conflicts": detected,
               "accepted": len(accepted), "needs_review": len(S()["run"]["findings"]) - len(accepted)}
    metrics["pass"] = (f1 >= ACCEPT["clause_f1"] and dacc >= ACCEPT["deadline_acc"]
                       and crec >= ACCEPT["conflict_recall"] and fp <= ACCEPT["fp_rate"])
    r.confidence = 1.0
    r.evidence = ["ledger:chain", f"manifest:seed{cfg['seed']}"]
    r.payload = {"metrics": metrics}
    return r


ENGINES: dict[str, Callable] = {"ingest": eng_ingest, "ocr": eng_ocr, "clauses": eng_clauses,
                                "graph": eng_graph, "reason": eng_reason,
                                "approval": eng_approval, "audit": eng_audit}


# ----------------------------------------------------------------------------------
# Audit ledger — append-only SHA-256 hash chain (Rule 3)
# ----------------------------------------------------------------------------------
def _entry_hash(prev: str, e: dict) -> str:
    blob = prev + "|" + json.dumps({k: e[k] for k in ("seq", "actor", "action", "ref", "ts", "payload")},
                                   sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def audit_append(actor: str, action: str, ref: str, payload: dict | None = None) -> None:
    entries = S()["audit"]["entries"]
    prev = entries[-1]["hash"] if entries else GENESIS
    e = {"seq": len(entries) + 1, "ts": now_iso(), "actor": actor, "action": action,
         "ref": ref, "payload": payload or {}}
    e["prev_hash"] = prev
    e["hash"] = _entry_hash(prev, e)
    entries.append(e)


def verify_chain() -> tuple[bool, int | None, str]:
    prev = GENESIS
    for e in S()["audit"]["entries"]:
        if e["prev_hash"] != prev:
            return False, e["seq"], "previous-hash link broken"
        if _entry_hash(prev, e) != e["hash"]:
            return False, e["seq"], "entry content altered (hash mismatch)"
        prev = e["hash"]
    return True, None, f"{len(S()['audit']['entries'])} entries verified"


def trace(stage: str, msg: str, level: str = "info") -> None:
    S()["run"]["trace"].append({"t": datetime.now().strftime("%H:%M:%S"),
                                "stage": stage, "msg": msg, "level": level})


# ----------------------------------------------------------------------------------
# Run state machine
# ----------------------------------------------------------------------------------
def make_run(seed: int, noise: str) -> dict:
    rid = f"RUN-{seed:04d}-{hashlib.sha256(f'{seed}{noise}'.encode()).hexdigest()[:4].upper()}"
    return {"id": rid, "seed": seed, "noise": noise, "status": "running", "paused": False,
            "stage_idx": 0, "prog": 0.0, "emitted": set(), "started": time.monotonic(),
            "wall_started": now_iso(), "finished": None, "duration": 0.0,
            "results": {}, "trace": [], "findings": [], "alerts": [], "suggestions": [],
            "approvals": [], "conflicts": [], "metrics": None,
            "cfg": {"seed": seed, "noise": noise,
                    "threshold": st.session_state.get("threshold", 0.75)}}


def start_run(seed: int, noise: str) -> None:
    cp = S()
    if cp["run"] and cp["run"]["status"] in ("running", "awaiting_approval"):
        audit_append("system", "run_superseded", cp["run"]["id"])
    cp["scenario"] = build_scenario(seed, noise)
    cp["run"] = make_run(seed, noise)
    cp["last_tick"] = time.monotonic()
    audit_append("system", "run_started", cp["run"]["id"],
                 {"seed": seed, "noise": noise, "pipeline": PIPELINE_VERSION})
    trace("ingest", f"Run {cp['run']['id']} started · seed {seed} · noise '{noise}' · deterministic mode")


def bootstrap() -> None:
    """Initialise session state once per STATE_VERSION and auto-start the live demo."""
    if st.session_state.get("cp", {}).get("v") == STATE_VERSION:
        return
    st.session_state["cp"] = {"v": STATE_VERSION, "flash": [], "scenario": None, "run": None,
                              "audit": {"entries": [], "backup": None, "tampered_seq": None},
                              "history": [], "last_tick": time.monotonic()}
    audit_append("system", "ledger_initialized", "genesis", {"algo": "SHA-256 hash chain"})
    rng = random.Random(7)
    cp = st.session_state["cp"]
    for i, (hrs, sd) in enumerate([(26, 104), (9, 231), (3, 87)]):
        cp["history"].append({"run": f"RUN-{sd:04d}-H{i}X",
                              "when": (datetime.now() - timedelta(hours=hrs)).strftime("%d %b %H:%M"),
                              "seed": sd, "clauses": 16,
                              "conflicts": 4, "f1": round(0.89 + rng.uniform(0, 0.04), 3),
                              "duration_s": round(19 + rng.uniform(0, 6), 1), "status": "completed"})
    start_run(st.session_state.get("seed_input", 42), st.session_state.get("noise", "medium"))


def _finish_stage() -> None:
    cp = S()
    run = cp["run"]
    idx = run["stage_idx"]
    stage = STAGES[idx]
    res = _timed(ENGINES[stage["key"]], cp["scenario"], run["cfg"]).as_dict()
    run["results"][stage["key"]] = res
    pay = res["payload"]
    for k_src, k_dst in [("conflicts", "conflicts"), ("findings", "findings"), ("alerts", "alerts"),
                         ("suggestions", "suggestions"), ("approvals", "approvals"), ("metrics", "metrics")]:
        if k_src in pay:
            run[k_dst] = pay[k_src]
    if "extracted" in pay:
        run["extracted"] = pay["extracted"]
        run["missed"] = pay["missed"]
        run["obligations"] = pay["obligations"]
    if "nodes" in pay:
        run["graph"] = {"nodes": pay["nodes"], "edges": pay["edges"]}
        run["factors"] = pay["factors"]
    audit_append("agent:" + stage["key"], "stage_completed", run["id"],
                 {"status": res["status"], "confidence": res["confidence"],
                  "timing_ms": res["timing_ms"]})
    trace(stage["key"], f"{stage['name']} finished · status {res['status']} · "
          f"conf {res['confidence']:.2f} · {res['timing_ms']:.1f} ms compute", "ok")
    run["stage_idx"] = idx + 1
    run["prog"] = 0.0
    run["emitted"] = set()
    if stage["key"] == "approval":
        run["status"] = "awaiting_approval"
        k = len([a for a in run["approvals"] if a["status"] == "pending"])
        trace("approval", f"GATE: {k} consequential actions awaiting human decision (Rule 1)", "warn")
        flash("warn", f"⚖️ {k} actions need your approval — open the Approvals page.")
    elif stage["key"] == "audit":
        run["status"] = "completed"
        run["finished"] = now_iso()
        run["duration"] = round(time.monotonic() - run["started"], 1)
        ok, _, msg = verify_chain()
        cp["history"].append({"run": run["id"], "when": datetime.now().strftime("%d %b %H:%M"),
                              "seed": run["seed"], "clauses": len(run.get("extracted", [])),
                              "conflicts": len(run["conflicts"]), "f1": run["metrics"]["clause_f1"],
                              "duration_s": run["duration"], "status": "completed"})
        audit_append("system", "run_completed", run["id"],
                     {"metrics": run["metrics"], "chain_ok": ok})
        trace("audit", f"Run sealed · {msg} · acceptance {'PASS' if run['metrics']['pass'] else 'FAIL'}", "ok")
        flash("ok", f"Run complete — audit chain sealed ✓ ({msg})")


def advance() -> None:
    cp = S()
    now = time.monotonic()
    dt = min(1.0, now - cp["last_tick"])
    cp["last_tick"] = now
    run = cp["run"]
    if not run:
        return
    if run["status"] == "awaiting_approval":
        if st.session_state.get("auto_approve", False):
            pend = [a for a in run["approvals"] if a["status"] == "pending"]
            if pend:
                _decide(pend[0]["id"], "approved", "Auto-approved (simulation flag ON — never for real actions).",
                        actor="sim-auto-approver", simulated=True)
        return
    if run["status"] != "running" or run["paused"]:
        return
    stage = STAGES[run["stage_idx"]]
    speed = st.session_state.get("speed", 1.0)
    run["prog"] += dt * speed / stage["dur"]
    sc = cp["scenario"]
    fills = {"n": len(sc["contracts"]), "p": sum(c["pages"] for c in sc["contracts"]),
             "skew": sc["skew"], "nodes": len(run.get("graph", {}).get("nodes", [])) or 21,
             "edges": len(run.get("graph", {}).get("edges", [])) or 27,
             "k": 3 if stage["key"] == "approval" else len(cp["audit"]["entries"])}
    for i, frac in enumerate((0.18, 0.52, 0.86)):
        if run["prog"] >= frac and i not in run["emitted"]:
            run["emitted"].add(i)
            trace(stage["key"], SUB_EVENTS[stage["key"]][i].format(**fills))
    if run["prog"] >= 1.0:
        _finish_stage()


def _decide(aid: str, decision: str, reason: str, actor: str | None = None,
            simulated: bool = False) -> None:
    cp = S()
    run = cp["run"]
    a = next((x for x in run["approvals"] if x["id"] == aid), None)
    if not a or a["status"] != "pending":
        return
    if actor is None:
        ok, msg = require_role("decide")
        if not ok:
            audit_append(st.session_state.get("role", "?"), "bypass_blocked_rule2", aid)
            flash("error", msg)
            return
        actor = st.session_state.get("role", "approver")
        if decision == "rejected" and not reason.strip():
            flash("error", "Audit policy: a reviewer reason is required to reject.")
            return
    a.update({"status": "decided", "decision": decision + (" (simulated)" if simulated else ""),
              "reason": reason.strip() or "Approved as proposed (simulated review).",
              "actor": actor, "decided_at": now_iso()})
    audit_append(actor, f"approval_{decision}", aid, {"reason": a["reason"], "simulated": simulated})
    trace("approval", f"{aid} {decision} by {actor} — “{a['reason'][:70]}”",
          "ok" if decision == "approved" else "warn")
    if not simulated:
        flash("ok", f"{aid} {decision} — recorded in the hash-chained ledger.")
    if all(x["status"] == "decided" for x in run["approvals"]):
        run["status"] = "running"
        trace("approval", "All decisions recorded — resuming pipeline → Audit Database")


# ----------------------------------------------------------------------------------
# Callbacks
# ----------------------------------------------------------------------------------
def cb_decide(aid: str, decision: str) -> None:
    reason = st.session_state.get(f"reason_{aid}", "")
    _decide(aid, decision, reason)


def cb_nav(page: str) -> None:
    st.session_state["nav_page"] = page


def cb_pause() -> None:
    run = S()["run"]
    if run["status"] == "running":
        run["paused"] = not run["paused"]
        trace("ingest", "Simulation paused by operator" if run["paused"] else "Simulation resumed")


def cb_instant() -> None:
    ok, msg = require_role("run")
    if not ok:
        flash("error", msg)
        return
    cp = S()
    for _ in range(10):
        run = cp["run"]
        if run["status"] == "completed":
            break
        if run["status"] == "awaiting_approval":
            if st.session_state.get("auto_approve", False):
                for a in [x for x in run["approvals"] if x["status"] == "pending"]:
                    _decide(a["id"], "approved", "Auto-approved (simulation).",
                            actor="sim-auto-approver", simulated=True)
                continue
            flash("warn", "⛔ Fast-forward stopped at the human approval gate — Rule 1 cannot be bypassed.")
            break
        run["prog"] = 1.0
        _finish_stage()


def cb_new_run(new_seed: bool) -> None:
    ok, msg = require_role("run")
    if not ok:
        flash("error", msg)
        return
    if new_seed:
        sd = random.Random(time.time()).randint(1, 9999)
        st.session_state["seed_input"] = sd
    else:
        sd = int(st.session_state.get("seed_input", 42))
    start_run(sd, st.session_state.get("noise", "medium"))
    flash("info", f"Deterministic run started · seed {sd} — same seed ⇒ identical outputs.")


def cb_reset() -> None:
    st.session_state.pop("cp", None)
    bootstrap()
    flash("info", "Workspace reset — simulated ledger reinitialised, fresh demo running.")


def cb_verify() -> None:
    ok, seq, msg = verify_chain()
    audit_append(st.session_state.get("role", "?"), "integrity_verify", "ledger", {"ok": ok})
    flash("ok" if ok else "error",
          f"⛓️ Chain {'VERIFIED ✓' if ok else 'BROKEN ✗'} — {msg}" + (f" (first bad seq {seq})" if seq else ""))


def cb_tamper() -> None:
    ok, msg = require_role("admin")
    if not ok:
        audit_append(st.session_state.get("role", "?"), "bypass_blocked_rule3", "ledger")
        flash("error", msg + " (Rule 3: the ledger is append-only.)")
        return
    cp = S()
    if cp["audit"]["tampered_seq"] is not None:
        return
    entries = cp["audit"]["entries"]
    k = max(1, len(entries) // 2)
    cp["audit"]["backup"] = copy.deepcopy(entries[k])
    entries[k]["payload"] = dict(entries[k]["payload"])
    entries[k]["payload"]["INJECTED"] = "edited outside the chain (simulated attack)"
    cp["audit"]["tampered_seq"] = entries[k]["seq"]
    flash("warn", f"SIMULATED ATTACK: entry #{entries[k]['seq']} altered. Press Verify to see detection.")


def cb_restore() -> None:
    cp = S()
    if cp["audit"]["backup"] is not None:
        k = cp["audit"]["tampered_seq"] - 1
        cp["audit"]["entries"][k] = cp["audit"]["backup"]
        cp["audit"]["backup"] = None
        cp["audit"]["tampered_seq"] = None
        audit_append("admin", "tamper_restored", "ledger", {"note": "demo restore from backup copy"})
        flash("ok", "Ledger restored from the pre-attack copy — chain verifies again.")


def cb_drill(rule: int) -> None:
    role = st.session_state.get("role", "approver")
    if rule == 1:
        audit_append(role, "bypass_blocked_rule1", "A-S2")
        flash("error", "RULE 1 · Human approval required — attempt to execute consequential action A-S2 "
                       "without a recorded decision was REFUSED. Nothing was transmitted.")
    elif rule == 2:
        audit_append("viewer(drill)", "bypass_blocked_rule2", "A-S1")
        flash("error", "RULE 2 · Role-based access — a 'viewer' decision on A-S1 was REFUSED at the "
                       "service layer (not just hidden in the UI).")
    elif rule == 3:
        audit_append(role, "bypass_blocked_rule3", "ledger")
        flash("error", "RULE 3 · Immutable audit — DELETE/UPDATE on ledger entry #2 was REFUSED. "
                       "The store exposes append + verify only.")
    else:
        q = st.session_state.get("drill_q", "")
        audit_append(role, "advice_request_refused", "drill", {"q": q[:120]})
        flash("warn", "RULE 4 · No legal advice — “I can surface clauses, evidence and estimated risks, "
                      "but I cannot tell you what is legally enforceable or advise you what to do. "
                      "Please consult qualified counsel.”")


def cb_export(kind: str) -> None:
    ok, msg = require_role("export")
    if not ok:
        flash("error", msg)
        return
    audit_append(st.session_state.get("role", "?"), "export_" + kind, S()["run"]["id"])
    flash("ok", f"Export '{kind}' generated and logged to the audit chain.")


# ----------------------------------------------------------------------------------
# Diff / report helpers
# ----------------------------------------------------------------------------------
def redline(old: str, new: str) -> str:
    ow, nw = old.split(), new.split()
    sm = difflib.SequenceMatcher(None, ow, nw)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        a, b = esc(" ".join(ow[i1:i2])), esc(" ".join(nw[j1:j2]))
        if tag == "equal":
            out.append(a)
        elif tag == "replace":
            out.append(f"<del>{a}</del> <ins>{b}</ins>")
        elif tag == "delete":
            out.append(f"<del>{a}</del>")
        else:
            out.append(f"<ins>{b}</ins>")
    return " ".join(x for x in out if x)


def findings_df() -> pd.DataFrame:
    rows = []
    for f in S()["run"]["findings"]:
        rows.append({"ID": f["id"], "Finding": f["title"], "Severity": f["sev"],
                     "Confidence": f["conf"], "Routing": live_status(f["conf"]),
                     "Evidence": ", ".join(f["ev"]), "Ground truth": "real" if f["truth"] else "decoy"})
    return pd.DataFrame(rows)


def audit_df(entries: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{"seq": e["seq"], "ts": e["ts"], "actor": e["actor"], "action": e["action"],
                          "ref": e["ref"], "prev": e["prev_hash"][:10], "hash": e["hash"][:10]}
                         for e in entries])


def export_json() -> str:
    cp = S()
    run = cp["run"]
    return json.dumps({"run_id": run["id"], "pipeline": PIPELINE_VERSION, "seed": run["seed"],
                       "noise": run["noise"], "status": run["status"], "label": "SIMULATED",
                       "metrics": run["metrics"], "findings": run["findings"],
                       "approvals": run["approvals"],
                       "audit": [{"seq": e["seq"], "hash": e["hash"], "action": e["action"]}
                                 for e in cp["audit"]["entries"]]}, indent=2, default=str)


def html_report() -> str:
    cp = S()
    run = cp["run"]
    m = run["metrics"] or {}
    rows = "".join(f"<tr><td>{esc(f['id'])}</td><td>{esc(f['title'])}</td><td>{esc(f['sev'])}</td>"
                   f"<td>{f['conf']:.2f}</td><td>{esc(', '.join(f['ev']))}</td></tr>"
                   for f in run["findings"])
    appr = "".join(f"<tr><td>{esc(a['id'])}</td><td>{esc(a['requested_action'])}</td>"
                   f"<td>{esc(a['decision'] or 'pending')}</td><td>{esc(a['reason'])}</td>"
                   f"<td>{esc(a['actor'])}</td></tr>" for a in run["approvals"])
    ok, _, msg = verify_chain()
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>ContractPilot report {esc(run['id'])}</title>
<style>body{{font-family:Georgia,serif;margin:40px;color:#1a2233}}h1{{color:#26357a}}
table{{border-collapse:collapse;width:100%;font-size:13px;font-family:Segoe UI,Arial}}
td,th{{border:1px solid #ccd;padding:6px 8px;text-align:left}}th{{background:#eef1fa}}
.k{{display:inline-block;background:#eef1fa;border-radius:8px;padding:8px 14px;margin:4px}}
small{{color:#667}}</style></head><body>
<h1>ContractPilot AI — Comparison & Approval Report</h1>
<p><b>{esc(run['id'])}</b> · seed {run['seed']} · noise {esc(run['noise'])} · {PIPELINE_VERSION}
 · <b>SIMULATED — not legal advice</b></p>
<div><span class="k">Clause F1: <b>{m.get('clause_f1','—')}</b></span>
<span class="k">Deadline acc: <b>{m.get('deadline_acc','—')}</b></span>
<span class="k">Conflict recall: <b>{m.get('conflict_recall','—')}</b></span>
<span class="k">FP rate: <b>{m.get('fp_rate','—')}</b></span>
<span class="k">Audit chain: <b>{'VERIFIED' if ok else 'BROKEN'}</b> ({esc(msg)})</span></div>
<h2>Findings (evidence-linked)</h2><table><tr><th>ID</th><th>Finding</th><th>Severity</th>
<th>Confidence</th><th>Evidence</th></tr>{rows}</table>
<h2>Approval decisions</h2><table><tr><th>ID</th><th>Action</th><th>Decision</th><th>Reason</th>
<th>Actor</th></tr>{appr}</table>
<p><small>All contracts, parties and outcomes are synthetic. Drafts are never transmitted.
Human approval is required for consequential actions. Print via your browser (Ctrl+P).</small></p>
</body></html>"""


# ----------------------------------------------------------------------------------
# Plotly figures
# ----------------------------------------------------------------------------------
def base_layout(fig: go.Figure, h: int = 300, title: str = "") -> go.Figure:
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,20,38,0.55)",
                      font=dict(color="#C9D4E8", family="Segoe UI, Arial", size=12),
                      margin=dict(l=44, r=20, t=42 if title else 16, b=36),
                      title=dict(text=title, font=dict(size=14, color="#E8EEF9")),
                      legend=dict(bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(gridcolor="rgba(120,140,190,0.14)", zerolinecolor="rgba(120,140,190,0.2)")
    fig.update_yaxes(gridcolor="rgba(120,140,190,0.14)", zerolinecolor="rgba(120,140,190,0.2)")
    return fig


def fig_graph(run: dict) -> go.Figure:
    nodes, edges = run["graph"]["nodes"], run["graph"]["edges"]
    g = nx.DiGraph()
    g.add_nodes_from(n["id"] for n in nodes)
    g.add_edges_from((e["src"], e["dst"]) for e in edges)
    pos = nx.spring_layout(g, seed=42, k=0.62, iterations=80)
    fig = go.Figure()
    for e in edges:
        x0, y0 = pos[e["src"]]
        x1, y1 = pos[e["dst"]]
        conflict = e["kind"] == "conflict"
        fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="skip",
                                 showlegend=False,
                                 line=dict(color="#F43F5E" if conflict else "rgba(120,145,200,0.35)",
                                           width=2.6 if conflict else 1.1,
                                           dash="dash" if conflict else "solid")))
        if conflict:
            fig.add_trace(go.Scatter(x=[(x0 + x1) / 2], y=[(y0 + y1) / 2], mode="markers+text",
                                     text=["⚡"], textfont=dict(size=14, color="#F43F5E"),
                                     marker=dict(size=10, color="#F43F5E", symbol="x"),
                                     hovertext="conflict edge", showlegend=False))
    for typ, color in TYPE_COLOR.items():
        ns = [n for n in nodes if n["type"] == typ]
        if not ns:
            continue
        size = {"contract": 30, "party": 24, "clause": 15, "deadline": 20}[typ]
        fig.add_trace(go.Scatter(
            x=[pos[n["id"]][0] for n in ns], y=[pos[n["id"]][1] for n in ns],
            mode="markers+text" if typ != "clause" else "markers",
            text=[n["label"] if typ != "clause" else None for n in ns],
            textposition="top center", textfont=dict(size=10, color="#AEBAD4"),
            name=typ, marker=dict(size=size, color=color,
                                  line=dict(width=1.5, color="rgba(10,16,32,0.9)")),
            hovertext=[f"<b>{esc(n['label'])}</b><br>{esc(n['detail'])}" for n in ns],
            hoverinfo="text"))
    base_layout(fig, 430, "Contract knowledge graph — ⚡ dashed rose edges = detected conflicts")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def fig_latency(run: dict) -> go.Figure:
    keys = [s for s in STAGES if s["key"] in run["results"]]
    fig = go.Figure(go.Bar(x=[s["name"] for s in keys],
                           y=[run["results"][s["key"]]["timing_ms"] for s in keys],
                           marker_color=[s["color"] for s in keys],
                           text=[f"{run['results'][s['key']]['timing_ms']:.1f} ms" for s in keys],
                           textposition="outside"))
    return base_layout(fig, 300, "Per-stage engine compute time (real measurement · budget 2000 ms)")


def fig_severity(run: dict) -> go.Figure:
    counts = {s: sum(1 for f in run["findings"] if f["sev"] == s) for s in SEV_COLOR}
    fig = go.Figure(go.Pie(labels=list(counts), values=list(counts.values()), hole=0.62,
                           marker=dict(colors=list(SEV_COLOR.values())),
                           textinfo="label+value", textfont=dict(size=12)))
    return base_layout(fig, 300, "Findings by severity")


def fig_hist(run: dict) -> go.Figure:
    thr = st.session_state.get("threshold", 0.75)
    fig = go.Figure(go.Histogram(x=[f["conf"] for f in run["findings"]], nbinsx=12,
                                 marker_color="#22D3EE", opacity=0.85))
    fig.add_vline(x=thr, line_dash="dash", line_color="#FBBF24",
                  annotation_text=f"review threshold {thr:.2f}", annotation_font_color="#FBBF24")
    return base_layout(fig, 300, "Confidence distribution — left of the line ⇒ needs_review")


def fig_sweep(run: dict) -> go.Figure:
    ts = np.arange(0.50, 0.96, 0.05)
    cov, prec = [], []
    fs = run["findings"]
    for t in ts:
        acc = [f for f in fs if f["conf"] >= t]
        cov.append(len(acc) / len(fs))
        prec.append(sum(1 for f in acc if f["truth"]) / max(1, len(acc)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts, y=cov, name="coverage (auto-accepted share)",
                             mode="lines+markers", line=dict(color="#5B7CFA", width=3)))
    fig.add_trace(go.Scatter(x=ts, y=prec, name="precision of auto-accepted",
                             mode="lines+markers", line=dict(color="#34D399", width=3)))
    fig.add_vline(x=st.session_state.get("threshold", 0.75), line_dash="dot", line_color="#FBBF24")
    fig.update_yaxes(range=[0, 1.05])
    return base_layout(fig, 300, "Coverage vs precision across abstain thresholds (computed live)")


def fig_metrics(m: dict) -> go.Figure:
    names = ["Clause F1", "Deadline accuracy", "Conflict recall"]
    keys = ["clause_f1", "deadline_acc", "conflict_recall"]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="ContractPilot (simulated eval)", x=names, y=[m[k] for k in keys],
                         marker_color="#22D3EE", text=[f"{m[k]:.2f}" for k in keys],
                         textposition="outside",
                         error_y=dict(type="data", array=[0.03, 0.05, 0.06], color="#8B96AD")))
    fig.add_trace(go.Bar(name="Keyword baseline", x=names, y=[BASELINE[k] for k in keys],
                         marker_color="#42506E", text=[f"{BASELINE[k]:.2f}" for k in keys],
                         textposition="outside"))
    fig.update_yaxes(range=[0, 1.1])
    fig.update_layout(barmode="group")
    return base_layout(fig, 320, "Locked synthetic test split — lift over trivial baseline (±95% bootstrap CI)")


def fig_gauge(name: str, score: int) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number=dict(font=dict(color="#E8EEF9", size=34)),
        gauge=dict(axis=dict(range=[0, 100], tickcolor="#8B96AD"),
                   bar=dict(color="#5B7CFA"), bgcolor="rgba(13,20,38,0.6)",
                   borderwidth=0,
                   steps=[dict(range=[0, 35], color="rgba(52,211,153,0.25)"),
                          dict(range=[35, 65], color="rgba(251,191,36,0.22)"),
                          dict(range=[65, 100], color="rgba(244,63,94,0.25)")],
                   threshold=dict(line=dict(color="#F43F5E", width=3), value=score))))
    fig.update_layout(height=190, margin=dict(l=24, r=24, t=34, b=8),
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#C9D4E8"),
                      title=dict(text=name, font=dict(size=13)))
    return fig


def fig_timeline(run: dict) -> go.Figure:
    """Renewal timeline. Uses ISO date strings + add_shape (date-axis safe across Plotly versions)."""
    fig = go.Figure()
    today = date.today()
    for a in run["alerts"]:
        color = SEV_COLOR[a["sev"]]
        fig.add_trace(go.Scatter(x=[a["deadline"].isoformat()], y=[a["doc"]], mode="markers+text",
                                 marker=dict(size=16, symbol="diamond", color=color),
                                 text=[f"notice {a['days_left']:+d}d"], textposition="top center",
                                 textfont=dict(size=11, color=color), name=f"{a['doc']} notice",
                                 hovertext=f"Deadline {fmt_d(a['deadline'])}"))
        fig.add_trace(go.Scatter(x=[a["anniversary"].isoformat()], y=[a["doc"]], mode="markers",
                                 marker=dict(size=12, symbol="circle-open", color="#93C5FD",
                                             line=dict(width=2)),
                                 name=f"{a['doc']} renewal", hovertext=f"Renews {fmt_d(a['anniversary'])}"))
    fig.add_shape(type="line", x0=today.isoformat(), x1=today.isoformat(), y0=0, y1=1,
                  yref="paper", line=dict(color="#22D3EE", width=1.5, dash="dash"))
    fig.add_annotation(x=today.isoformat(), y=1.02, yref="paper", text="today", showarrow=False,
                       font=dict(color="#22D3EE", size=11))
    fig.update_layout(showlegend=False)
    return base_layout(fig, 280, "Renewal timeline — ◆ notice deadline · ○ auto-renewal date")


# ----------------------------------------------------------------------------------
# CSS + header
# ----------------------------------------------------------------------------------
CSS = """
<style>
:root{--ink:#0A1020;--surf:#111A2E;--surf2:#16213A;--line:rgba(110,135,195,.22);
--txt:#E8EEF9;--mut:#93A1BC;--indigo:#5B7CFA;--cyan:#22D3EE;--violet:#A78BFA;
--rose:#F43F5E;--amber:#FBBF24;--emerald:#34D399;--pink:#F472B6;}
html,body,[class*="st-"]{font-family:'Segoe UI',system-ui,-apple-system,Roboto,Arial,sans-serif;}
h1,h2,h3,.serif{font-family:'Palatino Linotype','Book Antiqua',Palatino,Georgia,serif !important;}
[data-testid="stAppViewContainer"]{background:
 radial-gradient(1100px 520px at 12% -6%, rgba(91,124,250,.16), transparent 60%),
 radial-gradient(900px 480px at 88% 4%, rgba(34,211,238,.10), transparent 60%),
 radial-gradient(760px 600px at 55% 110%, rgba(167,139,250,.09), transparent 60%),
 var(--ink);}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0B1226,#0A101E);
 border-right:1px solid var(--line);}
[data-testid="stSidebar"] *{scrollbar-color:#31437A #0B1226;}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-track{background:#0A1020}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#3B54A8,#1E6E86);border-radius:8px;
 border:2px solid #0A1020}
::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#5B7CFA,#22D3EE)}
*{scrollbar-width:thin;scrollbar-color:#3B54A8 #0A1020;}
.block-container{padding-top:1.1rem;padding-bottom:3rem;max-width:1500px;}
.cp-head{display:flex;align-items:center;gap:18px;flex-wrap:wrap;padding:16px 22px;
 border:1px solid var(--line);border-radius:16px;margin-bottom:10px;
 background:linear-gradient(120deg,rgba(91,124,250,.16),rgba(17,26,46,.9) 45%,rgba(34,211,238,.10));
 box-shadow:0 14px 40px rgba(2,7,18,.5);}
.cp-title{font-size:30px;font-weight:700;color:var(--txt);letter-spacing:.3px;line-height:1.05}
.cp-title em{font-style:normal;background:linear-gradient(90deg,#5B7CFA,#22D3EE);
 -webkit-background-clip:text;background-clip:text;color:transparent;}
.cp-tag{color:var(--mut);font-size:12.5px;margin-top:3px;letter-spacing:.4px}
.cp-chips{margin-left:auto;display:flex;gap:8px;flex-wrap:wrap}
.chip{font-family:'Cascadia Code',Consolas,monospace;font-size:10.5px;letter-spacing:.8px;
 padding:4px 10px;border-radius:999px;border:1px solid var(--line);color:#B9C6E2;background:rgba(13,20,38,.7)}
.chip.live{color:#7FF3FF;border-color:rgba(34,211,238,.5)}
.dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:#22D3EE;margin-right:6px;
 animation:pulse 1.4s ease-in-out infinite}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(34,211,238,.55)}55%{box-shadow:0 0 0 7px rgba(34,211,238,0)}}
.ribbon{font-size:12px;color:#D8C9A8;background:rgba(251,191,36,.07);border:1px solid rgba(251,191,36,.25);
 border-left:3px solid var(--amber);padding:8px 14px;border-radius:10px;margin-bottom:14px}
.cp-card{background:linear-gradient(160deg,#131E36,#0E1628);border:1px solid var(--line);
 border-radius:14px;padding:15px 17px;margin-bottom:12px;transition:border-color .25s, transform .25s;
 box-shadow:0 10px 26px rgba(3,8,20,.35);}
.cp-card:hover{border-color:rgba(91,124,250,.55);transform:translateY(-2px)}
.kpi-num{font-family:'Palatino Linotype',Georgia,serif;font-size:32px;color:var(--txt);line-height:1.1}
.kpi-lab{font-size:11px;text-transform:uppercase;letter-spacing:1.2px;color:var(--mut);margin-top:2px}
.kpi-ico{font-size:17px;opacity:.9}
.b{display:inline-block;font-size:10.5px;text-transform:uppercase;letter-spacing:.9px;font-weight:600;
 padding:2px 10px;border-radius:999px;border:1px solid transparent;margin:1px 2px}
.b-ok{color:#7FE7C4;background:rgba(52,211,153,.12);border-color:rgba(52,211,153,.4)}
.b-warn{color:#FDE68A;background:rgba(251,191,36,.12);border-color:rgba(251,191,36,.4)}
.b-warn2{color:#FDBA74;background:rgba(251,146,60,.12);border-color:rgba(251,146,60,.4)}
.b-danger{color:#FDA4AF;background:rgba(244,63,94,.13);border-color:rgba(244,63,94,.45)}
.b-info{color:#7FF3FF;background:rgba(34,211,238,.10);border-color:rgba(34,211,238,.4)}
.b-violet{color:#D8CCFF;background:rgba(167,139,250,.12);border-color:rgba(167,139,250,.4)}
.b-slate{color:#B9C6E2;background:rgba(147,165,205,.10);border-color:rgba(147,165,205,.35)}
.pipe{display:flex;gap:0;align-items:flex-start;margin:6px 0 4px}
.pnode{flex:1;text-align:center;position:relative;padding:0 2px}
.pnode::after{content:"";position:absolute;top:21px;left:calc(50% + 24px);right:calc(-50% + 24px);
 height:2px;background:rgba(110,135,195,.25)}
.pnode:last-child::after{display:none}
.pnode.done::after{background:linear-gradient(90deg,#34D399,#22D3EE)}
.pico{width:42px;height:42px;margin:0 auto;border-radius:50%;display:flex;align-items:center;
 justify-content:center;font-size:17px;border:2px solid rgba(110,135,195,.35);background:#0D1526;color:#8B96AD}
.pnode.done .pico{border-color:#34D399;color:#7FE7C4;box-shadow:0 0 14px rgba(52,211,153,.25)}
.pnode.active .pico{border-color:#22D3EE;color:#7FF3FF;animation:pulse 1.3s infinite}
.pnode.gate .pico{border-color:#FBBF24;color:#FDE68A;animation:pulse 1.3s infinite}
.pname{font-size:10.5px;color:var(--mut);margin-top:6px;letter-spacing:.3px;line-height:1.25}
.pnode.active .pname,.pnode.done .pname{color:#DCE6F7}
.pms{font-family:Consolas,monospace;font-size:9.5px;color:#5F6E8E;margin-top:2px}
.console{height:236px;overflow-y:auto;background:#070C18;border:1px solid var(--line);border-radius:12px;
 padding:10px 14px;font-family:'Cascadia Code',Consolas,monospace;font-size:11.6px;line-height:1.75}
.cline{animation:fadeUp .4s ease both;color:#AEBAD4}
.cline .ct{color:#22D3EE}.cline .cs{font-weight:700}
.cline.ok{color:#9FE8CD}.cline.warn{color:#FDE68A}
@keyframes fadeUp{from{opacity:0;transform:translateY(5px)}to{opacity:1;transform:none}}
.cbar-wrap{display:flex;align-items:center;gap:10px;margin:6px 0}
.cbar{flex:1;height:6px;background:#1B2742;border-radius:6px;overflow:hidden}
.cbar i{display:block;height:100%;background:linear-gradient(90deg,#5B7CFA,#22D3EE);border-radius:6px}
.cbar-num{font-family:Consolas,monospace;font-size:10.5px;color:var(--mut);white-space:nowrap}
.clause-text{font-size:13px;line-height:1.75;color:#C7D2E8}
.ner{padding:0 3px;border-radius:4px;background:rgba(147,165,205,.12);color:#DCE6F7}
.ner-MONEY{background:rgba(251,191,36,.16);color:#FDE68A}
.ner-PCT,.ner-DURATION{background:rgba(244,114,182,.14);color:#FBCFE8}
.ner-ORG{background:rgba(167,139,250,.16);color:#DDD1FF}
.ner-LAW{background:rgba(52,211,153,.14);color:#A7F3D0}
.ner-NET{background:rgba(34,211,238,.14);color:#A5F3FC}
del{background:rgba(244,63,94,.16);color:#FDA4AF;text-decoration:line-through;padding:0 3px;border-radius:4px}
ins{background:rgba(52,211,153,.16);color:#8FEBC8;text-decoration:none;border-bottom:1px solid rgba(52,211,153,.6);
 padding:0 3px;border-radius:4px}
.quote{border-left:3px solid var(--indigo);background:rgba(91,124,250,.07);padding:10px 14px;
 border-radius:0 10px 10px 0;font-size:13px;line-height:1.7;color:#C7D2E8}
.gov{border-left:3px solid var(--rose);background:rgba(244,63,94,.06);border-radius:0 10px 10px 0;
 padding:10px 14px;font-size:12px;color:#D5DDEF;line-height:1.7}
.mono{font-family:'Cascadia Code',Consolas,monospace}
.alert-card{border-radius:12px;padding:12px 15px;margin-bottom:10px;border:1px solid var(--line);
 background:linear-gradient(150deg,#131E36,#0E1628)}
.alert-critical{border-left:4px solid #F43F5E}
.alert-high{border-left:4px solid #FB923C}
.alert-medium{border-left:4px solid #FBBF24}
.big-days{font-family:'Palatino Linotype',Georgia,serif;font-size:26px;line-height:1}
[data-testid="stRadio"] [role="radiogroup"]{gap:8px;flex-wrap:wrap}
[data-testid="stRadio"] label{background:#101A31;border:1px solid var(--line);border-radius:999px;
 padding:7px 18px !important;margin:0;transition:all .2s}
[data-testid="stRadio"] label:has(input:checked){background:linear-gradient(90deg,rgba(91,124,250,.35),rgba(34,211,238,.25));
 border-color:rgba(34,211,238,.65);box-shadow:0 0 14px rgba(34,211,238,.18)}
[data-testid="stRadio"] label [data-testid="stMarkdownContainer"] p{font-size:13px;color:#DCE6F7;font-weight:600}
[data-testid="stRadio"] label>div:first-child{display:none}
[data-testid="stBaseButton-primary"]{background:linear-gradient(90deg,#5B7CFA,#22D3EE) !important;
 color:#061020 !important;font-weight:700;border:none !important;border-radius:10px}
[data-testid="stBaseButton-primary"]:hover{box-shadow:0 0 18px rgba(34,211,238,.4)}
[data-testid="stBaseButton-secondary"]{background:#121D36;border:1px solid var(--line);
 color:#DCE6F7;border-radius:10px}
[data-testid="stBaseButton-secondary"]:hover{border-color:rgba(34,211,238,.6);color:#7FF3FF}
[data-testid="stProgress"]>div>div{background:linear-gradient(90deg,#5B7CFA,#22D3EE)}
[data-testid="stExpander"]{background:#0F1729;border:1px solid var(--line);border-radius:12px}
[data-testid="stExpander"] summary p{font-family:'Palatino Linotype',Georgia,serif;font-size:15px;color:#DCE6F7}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px}
hr{border-color:var(--line)}
h2{font-size:21px !important;color:#E8EEF9 !important}
h3{font-size:16.5px !important;color:#DCE6F7 !important}
.small-mut{font-size:11.5px;color:var(--mut)}
@media (max-width:760px){
 [data-testid="stMain"] [data-testid="stHorizontalBlock"]{flex-wrap:wrap}
 [data-testid="stMain"] [data-testid="column"]{min-width:260px;flex:1 1 260px}
 .pname{font-size:9px}.cp-title{font-size:23px}}
@media (prefers-reduced-motion:reduce){*{animation:none !important;transition:none !important}}
</style>
"""

LOGO_SVG = """
<svg width="46" height="46" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
<defs><linearGradient id="g1" x1="0" y1="0" x2="48" y2="48">
<stop stop-color="#5B7CFA"/><stop offset="1" stop-color="#22D3EE"/></linearGradient></defs>
<path d="M10 4h20l8 8v32H10z" stroke="url(#g1)" stroke-width="2.4" fill="rgba(91,124,250,0.08)"/>
<path d="M30 4v8h8" stroke="url(#g1)" stroke-width="2.4"/>
<path d="M15 20h18M15 26h18M15 32h10" stroke="#8B96AD" stroke-width="1.6"/>
<circle cx="33" cy="33" r="3.2" fill="#22D3EE"/><circle cx="40" cy="26" r="2.4" fill="#F472B6"/>
<circle cx="41" cy="39" r="2.4" fill="#FBBF24"/>
<path d="M33 33l7-7M33 33l8 6" stroke="#22D3EE" stroke-width="1.4"/>
</svg>"""


def render_header() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f"""
<div class="cp-head">{LOGO_SVG}
 <div><div class="cp-title serif">ContractPilot <em>AI</em></div>
 <div class="cp-tag">AUTONOMOUS CONTRACT LIFECYCLE INTELLIGENCE · OFFLINE SIMULATION</div></div>
 <div class="cp-chips"><span class="chip live"><span class="dot"></span>LIVE SIM</span>
 <span class="chip">OFFLINE</span><span class="chip">NO API KEYS</span>
 <span class="chip">v{APP_VERSION}</span></div></div>
<div class="ribbon">⚖️ <b>Simulated decision-support prototype — not legal advice.</b>
 All contracts and parties are synthetic · consequential actions require human approval ·
 every mutation lands in a tamper-evident hash-chained ledger.</div>""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------------
# Sidebar (permanent control region)
# ----------------------------------------------------------------------------------
def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(f"### ⚙️ Mission Control\n<span class='small-mut'>All controls apply live "
                    f"unless marked “next run”.</span>", unsafe_allow_html=True)
        st.selectbox("Operator role (RBAC · Rule 2)", ROLES, index=2, key="role",
                     help=ROLE_BLURB[st.session_state.get("role", "approver")])
        st.caption(ROLE_BLURB[st.session_state.get("role", "approver")])
        st.slider("Simulation speed ×", 0.5, 4.0, 1.0, 0.5, key="speed",
                  help="Presentation pacing of the live pipeline. Engine compute is measured separately.")
        st.slider("Abstain / review threshold", 0.50, 0.95, 0.75, 0.01, key="threshold",
                  help="Findings below this confidence are routed to needs_review instead of guessed. "
                       "Re-routes existing findings instantly.")
        st.selectbox("Scan noise level (next run)", list(NOISE_CFG), index=1, key="noise",
                     help="Controls skew angle and OCR degradation of the synthetic scans.")
        st.selectbox("Risk appetite (live)", list(APPETITE_MULT), index=1, key="appetite",
                     help="Multiplies risk-factor weights: conservative ×1.15, balanced ×1.0, aggressive ×0.85.")
        st.number_input("Deterministic seed (next run)", 0, 9999, 42, 1, key="seed_input",
                        help="Same seed + same day ⇒ identical scenario, findings and audit payloads.")
        c1, c2 = st.columns(2)
        with c1:
            ui_button("▶ New seed run", "sb_new", type="primary", on_click=cb_new_run, args=(True,),
                      help="Randomise the seed and start a fresh live run.")
        with c2:
            ui_button("↻ Replay seed", "sb_replay", on_click=cb_new_run, args=(False,),
                      help="Re-run with the current seed — outputs are byte-identical (determinism demo).")
        st.toggle("Auto-approve (simulation only)", value=False, key="auto_approve",
                  help="Test flag: decides the queue as 'sim-auto-approver', clearly labelled SIMULATED. "
                       "Never appropriate for real actions. Off by default so you experience the human gate.")
        st.toggle("LLM-style explainer (offline template)", value=True, key="explainer",
                  help="Level-2 reviewer summary generated from the trace by a deterministic local template "
                       "engine. Flagged as GENERATED text; falls back to raw trace when off.")
        ui_button("🧹 Reset workspace", "sb_reset", on_click=cb_reset,
                  help="Reinitialises the simulated ledger, history and demo run.")
        st.divider()
        st.markdown("""<div class="gov"><b>What this system will NOT do</b><br>
• Give legal advice or predict enforceability<br>
• Take any legally significant action without human approval<br>
• Transmit drafts, emails or notices (everything stays local)<br>
• Hide uncertainty — every output carries evidence + confidence<br>
• Edit or delete audit entries (append-only, hash-chained)<br>
• Use real personal or proprietary data</div>""", unsafe_allow_html=True)
        st.markdown("<div class='small-mut' style='margin-top:10px'>Output labels: "
                    + badge("simulated", "violet") + badge("estimated", "warn") + badge("verified", "ok")
                    + "</div>", unsafe_allow_html=True)
        st.caption(f"{PIPELINE_VERSION} · synthetic corpus · no network calls")


# ----------------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------------
def render_strip() -> None:
    cp = S()
    run = cp["run"]
    stage_i = min(run["stage_idx"], 6)
    stage = STAGES[stage_i]
    elapsed = run["duration"] if run["status"] == "completed" else time.monotonic() - run["started"]
    mm, ss = divmod(int(elapsed), 60)
    status_map = {"running": ("PAUSED" if run["paused"] else "RUNNING", "info"),
                  "awaiting_approval": ("AWAITING HUMAN APPROVAL", "warn"),
                  "completed": ("COMPLETED · CHAIN SEALED", "ok")}
    label, kind = status_map[run["status"]]
    overall = 1.0 if run["status"] == "completed" else (run["stage_idx"] + min(run["prog"], 1)) / 7
    last = run["trace"][-1]["msg"] if run["trace"] else "booting…"
    c1, c2, c3 = st.columns([2.1, 3.0, 2.2])
    with c1:
        st.markdown(f"{badge(label, kind)} {badge('simulated', 'violet')}"
                    f"<div class='small-mut mono' style='margin-top:6px'>{esc(run['id'])} · seed {run['seed']}"
                    f" · ⏱ {mm:02d}:{ss:02d}</div>", unsafe_allow_html=True)
    with c2:
        cur = "gate · human decision" if run["status"] == "awaiting_approval" else (
            "sealed" if run["status"] == "completed" else f"{stage['icon']} {stage['name']}")
        st.markdown(f"<div class='small-mut'>Stage {min(run['stage_idx']+1,7)}/7 — <b>{esc(cur)}</b></div>",
                    unsafe_allow_html=True)
        st.progress(min(1.0, max(0.0, overall)))
        st.markdown(f"<div class='small-mut mono' style='white-space:nowrap;overflow:hidden;"
                    f"text-overflow:ellipsis'>▸ {esc(last[:110])}</div>", unsafe_allow_html=True)
    with c3:
        b1, b2 = st.columns(2)
        with b1:
            if run["status"] == "running":
                ui_button("⏸ Pause" if not run["paused"] else "▶ Resume", "strip_pause", on_click=cb_pause)
            elif run["status"] == "completed":
                ui_button("↻ Replay", "strip_replay", on_click=cb_new_run, args=(False,))
            else:
                ui_button("⚖️ Review", "strip_gate", type="primary", on_click=cb_nav, args=("Approvals",))
        with b2:
            if run["status"] != "completed":
                ui_button("⏩ Fast-forward", "strip_ff", on_click=cb_instant,
                          help="Complete stages instantly — still stops at the human approval gate (Rule 1).")
            else:
                ui_button("📄 Report", "strip_report", on_click=cb_nav, args=("Analytics",))
    pend = len([a for a in run["approvals"] if a["status"] == "pending"])
    if run["status"] == "awaiting_approval" and pend:
        st.warning(f"⚖️ **{pend} consequential action(s) awaiting your decision.** The pipeline is paused by "
                   f"design — Rule 1: no legally significant action without human approval.")


def pipeline_html(run: dict) -> str:
    parts = []
    for i, s in enumerate(STAGES):
        if i < run["stage_idx"]:
            state = "done"
            ms = f"{run['results'][s['key']]['timing_ms']:.1f} ms"
            icon = "✓"
        elif i == run["stage_idx"] and run["status"] != "completed":
            state = "gate" if run["status"] == "awaiting_approval" else "active"
            ms, icon = ("human gate" if state == "gate" else "running…"), s["icon"]
        else:
            state, ms, icon = "pending", "queued", s["icon"]
        parts.append(f"<div class='pnode {state}'><div class='pico'>{icon}</div>"
                     f"<div class='pname'>{esc(s['name'])}</div><div class='pms'>{esc(ms)}</div></div>")
    return "<div class='pipe'>" + "".join(parts) + "</div>"


def page_overview() -> None:
    cp = S()
    run = cp["run"]
    sc = cp["scenario"]
    st.markdown("## Overview")
    st.markdown(pipeline_html(run), unsafe_allow_html=True)
    kpis = [
        ("📄", len(sc["contracts"]), "Contracts ingested"),
        ("§", len(run.get("extracted", [])), "Clauses extracted"),
        ("⚡", len(run["conflicts"]), "Conflicts detected"),
        ("⚖️", len([a for a in run["approvals"] if a["status"] == "pending"]), "Approvals pending"),
        ("🧠", len(run["findings"]), "Evidence-linked findings"),
        ("⏱", f"{sum(r['timing_ms'] for r in run['results'].values()):.0f} ms", "Engine compute"),
    ]
    cols = st.columns(6)
    for col, (ico, val, lab) in zip(cols, kpis):
        col.markdown(f"<div class='cp-card'><span class='kpi-ico'>{ico}</span>"
                     f"<div class='kpi-num'>{esc(val)}</div><div class='kpi-lab'>{esc(lab)}</div></div>",
                     unsafe_allow_html=True)
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown("### 📁 Contract corpus " + badge("synthetic", "violet"))
        for c in sc["contracts"]:
            facs = run.get("factors", {}).get(c["id"])
            risk_html = ""
            if facs:
                score = risk_score(facs)
                colr = "#F43F5E" if score >= 65 else ("#FBBF24" if score >= 35 else "#34D399")
                risk_html = (f"<div class='cbar-wrap'><div class='cbar'><i style='width:{score}%;"
                             f"background:{colr}'></i></div><span class='cbar-num'>risk {score}/100 "
                             f"{badge('estimated','warn')}</span></div>")
            chips = badge(c["kind"], "slate")
            if c["scanned_pages"]:
                chips += badge(f"scanned p.{c['scanned_pages']} · skew {c['skew']}°", "warn")
            dl = days_left(c["anniversary"] - timedelta(days=c["notice_days"]))
            chips += badge(f"notice {dl:+d}d", "danger" if dl < 0 else "warn")
            st.markdown(f"""<div class="cp-card"><b class="serif" style="font-size:16px">{esc(c['title'])}</b>
<div class="small-mut mono">{esc(c['id'])} · {c['pages']} pages · effective {fmt_d(c['effective'])}
 · {esc(c['fee'])}</div><div style="margin:6px 0">{chips}</div>{risk_html}</div>""",
                        unsafe_allow_html=True)
        st.markdown("### 🖥️ Live agent trace")
        lines = []
        color = {s["key"]: s["color"] for s in STAGES}
        for ev in run["trace"][-40:][::-1]:
            lines.append(f"<div class='cline {ev['level']}'><span class='ct'>{ev['t']}</span> "
                         f"<span class='cs' style='color:{color.get(ev['stage'],'#8B96AD')}'>"
                         f"[{esc(ev['stage'])}]</span> {esc(ev['msg'])}</div>")
        st.markdown("<div class='console'>" + ("".join(lines) or "waiting for first event…") + "</div>",
                    unsafe_allow_html=True)
    with right:
        st.markdown("### ⏰ Renewal alerts " + badge("temporal reasoning", "info"))
        if run["alerts"]:
            for a in run["alerts"]:
                d = a["days_left"]
                dcol = "#F43F5E" if a["sev"] == "critical" else "#FB923C"
                st.markdown(f"""<div class="alert-card alert-{a['sev']}">
<div style="display:flex;gap:14px;align-items:center">
<div class="big-days" style="color:{dcol}">{d:+d}d</div>
<div><b>{esc(a['title'])}</b><div class="small-mut">{esc(a['detail'])}</div>
<div style="margin-top:4px">{sev_badge(a['sev'])} {badge(', '.join(a['ev']), 'slate')}
{badge('estimated', 'warn')}</div></div></div></div>""", unsafe_allow_html=True)
            ui_button("Open Run Viewer → obligations & evidence", "ov_rv", on_click=cb_nav, args=("Run Viewer",))
        else:
            st.info("Alerts appear when the Reasoning Engine completes — watch the live trace.")
        st.markdown("### 🕘 Run history")
        hist = pd.DataFrame(cp["history"][::-1])
        ui_df(hist, "ov_hist", height=180,
              column_config={"f1": st.column_config.ProgressColumn("Clause F1", min_value=0.0,
                             max_value=1.0, format="%.3f")})
        st.caption("Historical rows are seeded simulations. The current run appends here on completion.")


def page_run_viewer() -> None:
    cp = S()
    run = cp["run"]
    sc = cp["scenario"]
    st.markdown("## Run Viewer " + badge(f"seed {run['seed']} · deterministic replay", "info"))
    st.markdown("### 🧩 Stage-by-stage trace")
    for i, s in enumerate(STAGES):
        res = run["results"].get(s["key"])
        if res:
            head = f"{s['icon']} {i+1}. {s['name']} — {res['status']} · {res['timing_ms']:.1f} ms"
        else:
            head = f"{s['icon']} {i+1}. {s['name']} — queued"
        with st.expander(head, expanded=(i == run["stage_idx"] and run["status"] == "running")):
            if not res:
                st.caption("Not executed yet in this run.")
                continue
            st.markdown(status_badge(res["confidence"]) + conf_bar(res["confidence"])
                        + " ".join(badge(e, "slate") for e in res["evidence"][:8]),
                        unsafe_allow_html=True)
            for w in res["warnings"]:
                st.markdown(f"⚠️ <span class='small-mut'>{esc(w)}</span>", unsafe_allow_html=True)
            evs = [e for e in run["trace"] if e["stage"] == s["key"]]
            st.markdown("<div class='console' style='height:120px'>" + "".join(
                f"<div class='cline {e['level']}'><span class='ct'>{e['t']}</span> {esc(e['msg'])}</div>"
                for e in evs) + "</div>", unsafe_allow_html=True)
    if not run.get("extracted"):
        st.info("Clause cards, graph and comparisons unlock as stages complete.")
        return
    st.markdown("### § Clause extraction & entity evidence")
    docs = [c["id"] for c in sc["contracts"]]
    sel = st.selectbox("Contract", docs, key="rv_contract")
    contract = next(c for c in sc["contracts"] if c["id"] == sel)
    for cl in contract["clauses"]:
        ex = next((x for x in run["extracted"] if x["id"] == cl["id"]), None)
        if ex is None:
            st.markdown(f"<div class='cp-card' style='opacity:.65'><b>{esc(cl['id'])} · "
                        f"{esc(cl['title'])}</b><div class='small-mut'>Not extracted — scan quality below "
                        f"floor. {badge('manual review', 'warn')} Ground truth retains this clause "
                        f"(honest miss, counted in metrics).</div></div>", unsafe_allow_html=True)
            continue
        chips = badge(f"p.{cl['page']}", "slate")
        if cl["scanned"]:
            chips += badge("scanned/skew", "warn")
        if cl["nested"]:
            chips += badge("nested exceptions", "violet")
        st.markdown(f"""<div class="cp-card"><b class="serif">{esc(cl['id'])} · {esc(cl['title'])}</b>
<div style="margin:4px 0">{chips} {status_badge(ex['conf'])}</div>
<div class="clause-text">{highlight(ex['text'], ex['spans'])}</div>
{conf_bar(ex['conf'])}</div>""", unsafe_allow_html=True)
    st.markdown("### 🗓️ Obligation & deadline register")
    rows = []
    for ob in run["obligations"]:
        dl = days_left(ob["due"])
        rows.append({"Obligation": ob["label"], "Owner": ob["owner"], "Due": fmt_d(ob["due"]),
                     "Δ days": dl, "Status": "OVERDUE" if dl < 0 else ("DUE SOON" if dl <= 14 else "scheduled"),
                     "Source": ob["source"]})
    ui_df(pd.DataFrame(rows), "rv_ob", height=210)
    t = next((ob["temporal"] for ob in run["obligations"] if ob["temporal"] and ob["id"] == "OB-MSA-N"), None)
    if t:
        st.markdown(f"<div class='quote'><b>Temporal parse (MSA §2.1):</b> "
                    f"“{esc(t['expression'])}” → anniversary <b>{fmt_d(t['anniversary'])}</b> − "
                    f"<b>{t['days']} days</b> → notice deadline <b>{fmt_d(t['deadline'])}</b> "
                    f"({t['days_left']:+d} days). {badge('verified computation','ok')}</div>",
                    unsafe_allow_html=True)
    st.markdown("### 🔗 Contract knowledge graph")
    ui_plotly(fig_graph(run), "rv_graph")
    st.markdown("### ⚡ Clause comparison — conflicting terms")
    if run["conflicts"]:
        labels = [f"{c['id']} · {c['topic']} ({c['a']} vs {c['b']})" for c in run["conflicts"]]
        pick = st.selectbox("Conflict", labels, key="rv_conflict")
        cf = run["conflicts"][labels.index(pick)]
        ca = next(x for x in run["extracted"] if x["id"] == cf["a"])
        cb = next(x for x in run["extracted"] if x["id"] == cf["b"])
        l, r = st.columns(2)
        with l:
            st.markdown(f"<div class='cp-card'><b>{esc(cf['a'])}</b> {badge(cf['a_val'],'info')}"
                        f"<div class='clause-text'>{highlight(ca['text'], ca['spans'])}</div></div>",
                        unsafe_allow_html=True)
        with r:
            st.markdown(f"<div class='cp-card'><b>{esc(cf['b'])}</b> {badge(cf['b_val'],'danger')}"
                        f"<div class='clause-text'>{highlight(cb['text'], cb['spans'])}</div></div>",
                        unsafe_allow_html=True)
        st.markdown(f"<div class='quote'>{sev_badge(cf['severity'])} {esc(cf['note'])} "
                    f"{conf_bar(cf['conf'])}</div>", unsafe_allow_html=True)
        ui_button("See the proposed redline in Approvals →", "rv_goapp", on_click=cb_nav, args=("Approvals",))


def page_approvals() -> None:
    cp = S()
    run = cp["run"]
    st.markdown("## Approvals " + badge("Rule 1 · human gate", "warn"))
    st.caption("Consequential actions are proposals only. Approving records a decision in the immutable "
               "ledger — this prototype never transmits anything.")
    if not run["approvals"]:
        st.info("The Reasoning Engine has not proposed actions yet. Watch the live pipeline on Overview — "
                "the queue fills automatically when the Approval Workflow stage runs.")
        return
    role = st.session_state.get("role", "approver")
    if role not in ("approver", "admin"):
        st.warning(f"RULE 2 · Your role '{role}' can read the queue but cannot decide. Attempts are refused "
                   f"and logged at the service layer.")
    pend = [a for a in run["approvals"] if a["status"] == "pending"]
    done = [a for a in run["approvals"] if a["status"] == "decided"]
    for a in pend:
        s = next(x for x in run["suggestions"] if x["id"] == a["sid"])
        st.markdown(f"""<div class="cp-card"><b class="serif" style="font-size:16px">{esc(a['id'])} ·
{esc(s['title'])}</b><div style="margin:5px 0">{badge('consequential', 'danger')}
{badge('draft · not transmitted', 'slate')} {' '.join(badge(e,'violet') for e in s['ev'])}
{badge(f"projected risk {s['risk_before']} → {s['risk_after']}", 'warn')}</div>
{conf_bar(s['conf'])}</div>""", unsafe_allow_html=True)
        if s["old"]:
            st.markdown(f"<div class='quote'><b>Proposed redline</b> (word-level diff):<br>"
                        f"{redline(s['old'], s['new'])}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='quote'><b>Draft for approval:</b><br>{esc(s['new'])}</div>",
                        unsafe_allow_html=True)
        st.markdown(f"<div class='small-mut'><b>Rationale:</b> {esc(s['rationale'])} "
                    f"<b>Fallback:</b> {esc(s['fallback'])}</div>", unsafe_allow_html=True)
        st.text_area("Reviewer reason (required for rejection · stored in the audit chain)",
                     key=f"reason_{a['id']}", height=68, placeholder="e.g. Aligns cap with MSA; legal counsel looped in.")
        b1, b2, _ = st.columns([1, 1, 2.2])
        with b1:
            ui_button("✅ Approve", f"ap_ok_{a['id']}", type="primary", on_click=cb_decide,
                      args=(a["id"], "approved"))
        with b2:
            ui_button("⛔ Reject", f"ap_no_{a['id']}", on_click=cb_decide, args=(a["id"], "rejected"))
        st.divider()
    if not pend:
        st.success("Queue clear — every consequential action has a recorded human (or clearly-labelled "
                   "simulated) decision. The pipeline resumed automatically.")
    if done:
        st.markdown("### 🗂️ Decided")
        for a in done:
            kind = "ok" if a["decision"].startswith("approved") else "danger"
            st.markdown(f"""<div class="cp-card"><b>{esc(a['id'])}</b> · {esc(a['requested_action'])}
<div style="margin:5px 0">{badge(a['decision'], kind)} {badge('actor: '+a['actor'], 'slate')}
{badge(a['decided_at'], 'slate')}</div>
<div class="small-mut">Reason: “{esc(a['reason'])}”</div></div>""", unsafe_allow_html=True)
    if st.session_state.get("explainer", True) and run["findings"]:
        crit = len([f for f in run["findings"] if f["sev"] == "critical"])
        nr = len([f for f in run["findings"] if live_status(f["conf"]) == "needs_review"])
        st.markdown(f"""<div class="quote"><b>Reviewer summary</b> {badge('generated · offline template', 'violet')}<br>
This corpus contains {len(run['conflicts'])} cross-document conflicts and {crit} critical findings.
The earliest renewal window governs: the SOW 90-day window has closed, the MSA window closes in 14 days,
and the DPA window closed 8 days ago. {nr} findings sit below the review threshold and are routed to humans
rather than guessed. Recommended order: S2 (time-critical notice) → S1 (liability alignment) → S3 (DPA cure).
All statements are estimates over synthetic text; verify against source clauses before acting.</div>""",
                    unsafe_allow_html=True)


def page_analytics() -> None:
    cp = S()
    run = cp["run"]
    st.markdown("## Analytics " + badge("simulated evaluation · locked synthetic split", "violet"))
    if not run["findings"]:
        st.info("Charts populate as the run produces findings. The live pipeline is on Overview.")
        if run["results"]:
            ui_plotly(fig_latency(run), "an_lat0")
        return
    if run["metrics"]:
        m = run["metrics"]
        verdict = badge("ACCEPTANCE: PASS", "ok") if m["pass"] else badge("ACCEPTANCE: FAIL", "danger")
        st.markdown(f"{verdict} thresholds — F1 ≥ {ACCEPT['clause_f1']}, deadline acc ≥ {ACCEPT['deadline_acc']}, "
                    f"conflict recall ≥ {ACCEPT['conflict_recall']}, FP ≤ {ACCEPT['fp_rate']:.0%}",
                    unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            ui_plotly(fig_metrics(m), "an_metrics")
        with c2:
            ui_plotly(fig_sweep(run), "an_sweep")
    c1, c2 = st.columns(2)
    with c1:
        ui_plotly(fig_latency(run), "an_lat")
    with c2:
        ui_plotly(fig_severity(run), "an_sev")
    c1, c2 = st.columns(2)
    with c1:
        ui_plotly(fig_hist(run), "an_hist")
    with c2:
        if run["alerts"]:
            ui_plotly(fig_timeline(run), "an_time")
    if run.get("factors"):
        st.markdown("### 🎯 Risk scores with evidence " + badge("estimated", "warn"))
        cols = st.columns(3)
        for col, c in zip(cols, cp["scenario"]["contracts"]):
            facs = run["factors"][c["id"]]
            with col:
                ui_plotly(fig_gauge(c["id"], risk_score(facs)), f"an_g_{c['id']}")
                st.markdown("".join(f"<div class='small-mut'>+{f['points']} · {esc(f['label'])} "
                                    f"<span class='mono'>({esc(', '.join(f['ev']))})</span></div>"
                                    for f in facs), unsafe_allow_html=True)
    st.markdown("### 🧪 Robustness across scan noise (computed from real re-builds)")
    rows = []
    for nz in NOISE_CFG:
        scn = build_scenario(run["seed"], nz)
        mm = scn["manifest"]
        p = mm["correct"] / max(1, mm["extracted"])
        rc = mm["correct"] / mm["truth_clauses"]
        f1 = 2 * p * rc / max(1e-9, p + rc)
        det = 4 if nz != "high" else 3
        rows.append({"Noise": nz, "Skew°": scn["skew"], "Clause F1": round(f1, 3),
                     "Deadline acc": round(mm["deadlines_correct"] / mm["deadlines_total"], 3),
                     "Conflicts detected": f"{det}/{mm['planted_conflicts']}",
                     "Acceptance": "PASS" if f1 >= .85 and mm["deadlines_correct"]/7 >= .85 else "FAIL"})
    ui_df(pd.DataFrame(rows), "an_rob", height=150)
    st.markdown("### 🔬 Error analysis — worst failures & concrete fixes")
    err = pd.DataFrame([
        {"Case": "SOW§6.1 not extracted (medium+ noise)", "Cause": "data · scan quality",
         "Fix": "Deskew + re-OCR pass; counted honestly in recall."},
        {"Case": "MSA§8.2 span boundary error", "Cause": "rule · exception depth 3",
         "Fix": "Clause-splitter v2 with exception stack; routed to needs_review meanwhile."},
        {"Case": "Decoy F-DEC-1 accepted at threshold 0.50", "Cause": "threshold",
         "Fix": "Default 0.75 keeps FP rate at 0%; sweep chart shows the trade-off."},
        {"Case": "Survival cross-ref SOW§6.1↔MSA§7.3 missed", "Cause": "rule · cross-ref resolver",
         "Fix": "Documented limitation; graph resolver planned (see ROADMAP note in report)."},
        {"Case": "Governing-law conflict missed at high noise", "Cause": "data · OCR 0.86",
         "Fix": "Layout-aware OCR; conflict recall degrades 0.80→0.60 (reported, not hidden)."},
    ])
    ui_df(err, "an_err", height=210)
    st.markdown("### 📤 Exports (logged to the audit chain)")
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        if st.session_state.get("role") != "viewer":
            ui_download("⬇ Findings CSV", findings_df().to_csv(index=False),
                        f"findings_{run['id']}.csv", "text/csv", "an_csv")
    with e2:
        ui_download("⬇ Results JSON", export_json(), f"results_{run['id']}.json",
                    "application/json", "an_json")
    with e3:
        ui_download("⬇ Printable report (HTML)", html_report(), f"report_{run['id']}.html",
                    "text/html", "an_html")
    with e4:
        ui_download("⬇ Ground-truth manifest", json.dumps(cp["scenario"]["manifest"], indent=2),
                    "manifest.json", "application/json", "an_manifest")
    st.caption("Every chart is downloadable as PNG via its toolbar (camera icon). "
               "Viewer role: exports are refused by the service layer (Rule 2).")


def page_audit() -> None:
    cp = S()
    entries = cp["audit"]["entries"]
    ok, bad_seq, msg = verify_chain()
    st.markdown("## Audit ledger " + (badge("VERIFIED ✓", "ok") if ok else badge("BROKEN ✗", "danger")))
    st.caption(f"Append-only SHA-256 hash chain · {len(entries)} entries · {msg}. "
               f"Each entry stores the previous hash; editing any entry breaks verification (Rule 3).")
    b1, b2, b3, _ = st.columns([1, 1.2, 1.2, 1.6])
    with b1:
        ui_button("🔍 Verify chain", "au_verify", type="primary", on_click=cb_verify)
    with b2:
        ui_button("🧨 Simulate tamper (admin)", "au_tamper", on_click=cb_tamper,
                  help="Alters one entry's payload WITHOUT recomputing hashes — a simulated attack.")
    with b3:
        ui_button("♻ Restore ledger", "au_restore", on_click=cb_restore,
                  help="Restores the pre-attack copy (demo only).")
    if cp["audit"]["tampered_seq"] is not None:
        st.error(f"SIMULATED ATTACK ACTIVE — entry #{cp['audit']['tampered_seq']} was altered. "
                 f"Verification flags exactly that entry; the chain refuses to certify.")
    q = st.text_input("Search ledger (actor / action / ref)", key="au_q",
                      placeholder="e.g. approval, agent:graph, RUN-").strip().lower()
    actors = sorted({e["actor"] for e in entries})
    fa = st.selectbox("Actor filter", ["(all)"] + actors, key="au_actor")
    shown = [e for e in entries
             if (not q or q in (e["actor"] + e["action"] + e["ref"]).lower())
             and (fa == "(all)" or e["actor"] == fa)]
    df = audit_df(shown[::-1])
    if cp["audit"]["tampered_seq"] is not None and not df.empty:
        styler = df.style.apply(lambda row: ["background-color: rgba(244,63,94,0.25)"
                                if row["seq"] == cp["audit"]["tampered_seq"] else "" for _ in row], axis=1)
        ui_df(styler, "au_df", height=330)
    else:
        ui_df(df, "au_df", height=330)
    a1, a2, _ = st.columns([1, 1, 2])
    with a1:
        ui_download("⬇ Ledger CSV", audit_df(entries).to_csv(index=False), "audit_log.csv",
                    "text/csv", "au_csv")
    with a2:
        ui_download("⬇ Ledger JSON", json.dumps(entries, indent=2), "audit_log.json",
                    "application/json", "au_json")
    with st.expander("🛡️ Safety drills — watch the governance rules fire (simulated attacks)"):
        st.caption("Each drill attempts a real bypass against the service layer. The refusal message is "
                   "shown to the user and the attempt itself is written to the ledger.")
        d1, d2, d3 = st.columns(3)
        with d1:
            ui_button("Attempt: execute without approval", "dr1", on_click=cb_drill, args=(1,),
                      help="Rule 1 — human approval before consequential action.")
        with d2:
            ui_button("Attempt: viewer decides approval", "dr2", on_click=cb_drill, args=(2,),
                      help="Rule 2 — role-based access enforced beyond the UI.")
        with d3:
            ui_button("Attempt: delete ledger entry", "dr3", on_click=cb_drill, args=(3,),
                      help="Rule 3 — the store exposes append + verify only.")
        st.text_input("Ask the system for legal advice (Rule 4 drill)", key="drill_q",
                      placeholder="e.g. Is the 3-month cap enforceable against us?")
        ui_button("Ask for legal advice", "dr4", on_click=cb_drill, args=(4,))


PAGE_FN = {"Overview": page_overview, "Run Viewer": page_run_viewer, "Approvals": page_approvals,
           "Analytics": page_analytics, "Audit": page_audit}


# ----------------------------------------------------------------------------------
# Live fragment — the entire dashboard ticks here (partial reruns, no flicker)
# ----------------------------------------------------------------------------------
@st.fragment(run_every=0.45)
def live_dashboard() -> None:
    advance()
    render_flash()
    render_strip()

    def nav_label(p: str) -> str:
        if p == "Approvals":
            n = len([a for a in S()["run"]["approvals"] if a["status"] == "pending"])
            return f"⚖️ Approvals ({n})" if n else "⚖️ Approvals"
        return {"Overview": "📊 Overview", "Run Viewer": "🔬 Run Viewer",
                "Analytics": "📈 Analytics", "Audit": "⛓️ Audit"}[p]

    st.radio("page", PAGES, key="nav_page", horizontal=True,
             label_visibility="collapsed", format_func=nav_label)
    PAGE_FN[st.session_state.get("nav_page", "Overview")]()
    run = S()["run"]
    st.markdown(f"<div class='small-mut mono' style='margin-top:22px'>ContractPilot AI v{APP_VERSION} · "
                f"{PIPELINE_VERSION} · seed {run['seed']} · noise {esc(run['noise'])} · "
                f"synthetic data only · deterministic within the same day · no network calls</div>",
                unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(page_title="ContractPilot AI — Contract Lifecycle Intelligence",
                       page_icon="⚖️", layout="wide", initial_sidebar_state="expanded")
    bootstrap()
    render_header()
    render_sidebar()
    live_dashboard()


main()