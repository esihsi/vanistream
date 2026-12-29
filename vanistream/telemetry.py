"""JSONL telemetry recorder + one-click Sarvam Beta Feedback Markdown exporter."""

from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TurnTelemetry:
    turn_id: str
    timestamp: float
    mode: str  # vanistream | raw_pro | flash_only
    live_api: bool
    user_text: str
    language_code: str
    prism_route: str  # pro | flash
    prism_pro_probability: float
    prism_emotion: str
    prism_latency_ms: float
    llm_latency_ms: float
    flash_ttfa_ms: float | None
    pro_ttfa_ms: float | None
    perceived_ttfa_ms: float
    total_turn_ms: float
    cache_hit_opener: bool
    cache_hit_pro: bool
    pro_transport: str  # stream | rest | skipped | fallback_flash | cancelled
    degraded_reason: str | None = None
    cancelled: bool = False
    warnings: list[str] = field(default_factory=list)
    request_ids: list[str] = field(default_factory=list)
    anomalies: list[str] = field(default_factory=list)
    tags_used: list[str] = field(default_factory=list)
    runway_margin_ms: float | None = None  # flash_opener_duration_ms - pro_ttfa_ms
    user_id: str = "legacy"
    llm_attempts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _redact_text(text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
    return f"[redacted len={len(text)} sha256={digest}]"


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 1)


class TelemetryStore:
    """Bounded in-memory + append-only JSONL store powering dashboards and feedback exports."""

    def __init__(
        self,
        path: Path | str,
        max_memory: int = 2000,
        redact_pii: bool = False,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_memory = max(50, max_memory)
        self.redact_pii = redact_pii
        self._events: deque[TurnTelemetry] = deque(maxlen=self.max_memory)
        self._total_recorded = 0
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
                self._events.append(TurnTelemetry(**raw))
                self._total_recorded += 1
            except Exception:
                continue

    def record(self, event: TurnTelemetry) -> None:
        if self.redact_pii and event.user_text and not event.user_text.startswith("[redacted "):
            event.user_text = _redact_text(event.user_text)
        self._events.append(event)
        self._total_recorded += 1
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")

    def _filter_events(self, user_id: str | None = None) -> list[TurnTelemetry]:
        if user_id is None:
            return list(self._events)
        return [e for e in self._events if e.user_id == user_id]

    def list_events(self, limit: int = 50, *, user_id: str | None = None) -> list[dict[str, Any]]:
        clamped = max(1, min(limit, 200))
        items = self._filter_events(user_id)[-clamped:]
        return [e.to_dict() for e in reversed(items)]

    def summary(self, *, user_id: str | None = None) -> dict[str, Any]:
        events = self._filter_events(user_id)
        vani = [e for e in events if e.mode == "vanistream"]
        raw = [e for e in events if e.mode == "raw_pro"]
        pro_ttfas = [e.pro_ttfa_ms for e in events if e.pro_ttfa_ms is not None]
        perceived_vani = [e.perceived_ttfa_ms for e in vani]
        perceived_raw = [e.perceived_ttfa_ms for e in raw]

        warning_count = sum(len(e.warnings) for e in events)
        anomaly_count = sum(len(e.anomalies) for e in events)
        degraded_count = sum(1 for e in events if e.degraded_reason)
        cancelled_count = sum(1 for e in events if e.cancelled)
        cache_hits = sum(1 for e in events if e.cache_hit_opener or e.cache_hit_pro)
        unique_users = len({e.user_id for e in events})
        llm_retry_turns = sum(1 for e in events if e.llm_attempts > 1)

        return {
            "total_turns": len(events),
            "vanistream_turns": len(vani),
            "raw_pro_turns": len(raw),
            "vanistream_ttfa_p50_ms": _percentile(perceived_vani, 50),
            "vanistream_ttfa_p95_ms": _percentile(perceived_vani, 95),
            "raw_pro_ttfa_p50_ms": _percentile(perceived_raw, 50),
            "raw_pro_ttfa_p95_ms": _percentile(perceived_raw, 95),
            "pro_backend_ttfa_p50_ms": _percentile(pro_ttfas, 50),
            "pro_backend_ttfa_p95_ms": _percentile(pro_ttfas, 95),
            "cache_hit_turns": cache_hits,
            "degraded_fallbacks": degraded_count,
            "cancelled_barge_ins": cancelled_count,
            "warnings_logged": warning_count,
            "anomalies_logged": anomaly_count,
            "unique_users": unique_users,
            "llm_retry_turns": llm_retry_turns,
        }

    def export_feedback_markdown(self, *, user_id: str | None = None) -> str:
        """Format captured warnings, anomalies, and latency stats for Sarvam Beta Feedback."""
        events = self._filter_events(user_id)
        s = self.summary(user_id=user_id)
        flagged = [
            e for e in events if e.warnings or e.anomalies or e.degraded_reason
        ]
        scope_label = f"user={user_id}" if user_id is not None else "all users"
        lines = [
            "# Bulbul v4 Pro — VaniStream Beta Field Report",
            "",
            f"- Generated: `{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}`",
            f"- Scope: `{scope_label}`",
            f"- Total turns logged: **{s['total_turns']}** "
            f"(VaniStream: {s['vanistream_turns']}, Raw Pro: {s['raw_pro_turns']})",
            f"- VaniStream perceived TTFA p50 / p95: "
            f"`{s['vanistream_ttfa_p50_ms']} ms` / `{s['vanistream_ttfa_p95_ms']} ms`",
            f"- Raw Pro TTFA p50 / p95: "
            f"`{s['raw_pro_ttfa_p50_ms']} ms` / `{s['raw_pro_ttfa_p95_ms']} ms`",
            f"- Pro backend TTFA p50 / p95: "
            f"`{s['pro_backend_ttfa_p50_ms']} ms` / `{s['pro_backend_ttfa_p95_ms']} ms`",
            f"- Warnings logged: **{s['warnings_logged']}** | "
            f"Acoustic anomalies: **{s['anomalies_logged']}** | "
            f"Degraded fallbacks: **{s['degraded_fallbacks']}** | "
            f"Barge-in cancels: **{s['cancelled_barge_ins']}**",
            "",
            "## Reproducible Warnings & Anomalies",
            "",
        ]
        if not flagged:
            lines.append("_No warnings, anomalies, or degradations logged yet._")
        else:
            lines.append("| Turn | Mode | Transport | Tags | Request IDs | Warnings / Anomalies | Reason |")
            lines.append("|---|---|---|---|---|---|---|")
            for e in flagged[-30:]:
                issues = ", ".join(e.warnings + e.anomalies) or "—"
                tags = ", ".join(e.tags_used) or "—"
                req_ids = ", ".join(e.request_ids) or "—"
                reason = e.degraded_reason or "—"
                lines.append(
                    f"| `{e.turn_id}` | `{e.mode}` | `{e.pro_transport}` | "
                    f"{tags} | `{req_ids}` | {issues} | {reason} |"
                )
        lines.append("")
        return "\n".join(lines)

    def export_bug_bundle(
        self,
        *,
        models: dict[str, str] | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        """Structured JSON diagnostic bundle for 1-click Sarvam beta bug reporting."""
        events = self._filter_events(user_id)
        flagged = [
            e.to_dict()
            for e in events
            if e.warnings or e.anomalies or e.degraded_reason
        ]
        return {
            "schema": "vanistream.bug_report.v1",
            "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "scope": f"user={user_id}" if user_id is not None else "all",
            "models": models or {},
            "summary": self.summary(user_id=user_id),
            "flagged_count": len(flagged),
            "flagged_turns": flagged[-50:],
        }
