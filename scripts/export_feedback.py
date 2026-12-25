#!/usr/bin/env python3
"""Export captured VaniStream telemetry & x-tts-warnings to Markdown for Sarvam Beta Feedback."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vanistream.config import Settings
from vanistream.telemetry import TelemetryStore


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Sarvam Beta Feedback Markdown report")
    parser.add_argument("--out", default="outputs/beta_feedback_report.md")
    args = parser.parse_args()

    settings = Settings.from_env()
    store = TelemetryStore(settings.telemetry_file)
    report = store.export_feedback_markdown()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"Wrote feedback report to {out_path}")
    print()
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
