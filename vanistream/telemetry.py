"""JSONL telemetry recorder + one-click Sarvam Beta Feedback Markdown exporter."""

from __future__ import annotations

import json
import time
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 1)


class TelemetryStore:
    """Append-only JSONL store powering the live dashboard and beta feedback export."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._events: list[TurnTelemetry] = []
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
            except Exception:
                continue

    def record(self, event: TurnTelemetry) -> None:
        self._events.append(event)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")

    def list_events(self, limit: int = 50) -> list[dict[str, Any]]:
        return [e.to_dict() for e in reversed(self._events[-limit:])]

    def summary(self) -> dict[str, Any]:
        vani = [e for e in self._events if e.mode == "vanistream"]
        raw = [e for e in self._events if e.mode == "raw_pro"]
        pro_ttfas = [e.pro_ttfa_ms for e in self._events if e.pro_ttfa_ms is not None]
        perceived_vani = [e.perceived_ttfa_ms for e in vani]
        perceived_raw = [e.perceived_ttfa_ms for e in raw]

        warning_count = sum(len(e.warnings) for e in self._events)
        anomaly_count = sum(len(e.anomalies) for e in self._events)
        degraded_count = sum(1 for e in self._events if e.degraded_reason)
        cancelled_count = sum(1 for e in self._events if e.cancelled)
        cache_hits = sum(1 for e in self._events if e.cache_hit_opener or e.cache_hit_pro)

        return {
            "total_turns": len(self._events),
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
        }

    def export_feedback_markdown(self) -> str:
        """Format captured warnings, anomalies, and latency stats for Sarvam Beta Feedback."""
        s = self.summary()
        flagged = [
            e for e in self._events if e.warnings or e.anomalies or e.degraded_reason
        ]
        lines = [
            "# Bulbul v4 Pro — VaniStream Beta Field Report",
            "",
            f"- Generated: `{time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}`",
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
