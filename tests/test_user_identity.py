import asyncio
import json

from fastapi.testclient import TestClient

from vanistream.config import Settings
from vanistream.orchestrator import TurnRequest
from vanistream.security import USER_COOKIE_NAME, USER_ID_RESPONSE_HEADER, resolve_user_identity
from vanistream.server import create_app
from vanistream.telemetry import TelemetryStore


def _make_app(tmp_path, **overrides):
    settings = Settings(
        mode="mock",
        cache_dir=tmp_path / "cache",
        telemetry_file=tmp_path / "cache" / "telemetry.jsonl",
        **overrides,
    )
    return create_app(settings)


def test_identity_cookie_and_header_namespace_isolation(tmp_path):
    app = _make_app(tmp_path)
    alice = TestClient(app)
    bob = TestClient(app)

    r_a1 = alice.get("/api/me")
    r_a2 = alice.get("/api/me")
    r_b = bob.get("/api/me")

    assert r_a1.status_code == 200
    uid_a = r_a1.json()["user_id"]
    uid_b = r_b.json()["user_id"]
    assert uid_a.startswith("u_") and len(uid_a) == 14
    assert r_a2.json()["user_id"] == uid_a  # stable via HttpOnly cookie
    assert uid_b != uid_a
    assert r_a1.headers[USER_ID_RESPONSE_HEADER] == uid_a

    # Cookie must be HttpOnly + SameSite=Lax and never leak raw token as user_id
    set_cookie = r_a1.headers.get("set-cookie", "")
    assert f"{USER_COOKIE_NAME}=" in set_cookie
    assert "HttpOnly" in set_cookie
    assert "SameSite=lax" in set_cookie.replace("SameSite=Lax", "SameSite=lax")

    # Header identity is namespaced to h_* so it cannot impersonate Alice's u_* ID
    spoof_uid, new_tok = resolve_user_identity(cookie_token=None, header_value=uid_a)
    assert spoof_uid == f"h_{uid_a}" and spoof_uid != uid_a and new_tok is None

    # /api/health stays identity-free (does not mint cookies)
    health_client = TestClient(app)
    rh = health_client.get("/api/health")
    assert rh.status_code == 200
    assert USER_COOKIE_NAME not in rh.headers.get("set-cookie", "")


def test_cancel_is_scoped_to_turn_owner(tmp_path):
    app = _make_app(tmp_path)
    orch = app.state.orchestrator
    orch.client.simulated_pro_ttfa_ms = 500
    client = TestClient(app)

    async def run():
        async def consume():
            return [
                e["event"]
                async for e in orch.run_turn_events(
                    TurnRequest(text="hello story", mode="raw_pro", turn_id="alice-turn", user_id="h_alice")
                )
            ]

        task = asyncio.create_task(consume())
        await asyncio.sleep(0.05)
        assert orch.is_turn_active("alice-turn") is True

        # Bob cannot cancel Alice's turn
        r_bob = client.post("/api/cancel/alice-turn", headers={"X-VaniStream-User": "bob"})
        assert r_bob.status_code == 403
        assert orch.is_turn_active("alice-turn") is True

        # Alice can cancel her own turn
        r_alice = client.post("/api/cancel/alice-turn", headers={"X-VaniStream-User": "alice"})
        assert r_alice.status_code == 200
        assert r_alice.json()["cancelled_tasks"] == 1
        events = await task
        assert "turn_cancelled" in events

    asyncio.run(run())


def test_rate_limit_scoped_per_user_with_ip_ceiling(tmp_path):
    app = _make_app(tmp_path, rate_limit_rpm=2)
    client = TestClient(app)

    # Alice and Bob behind the same IP each get their own 2 RPM bucket
    a_codes = [
        client.post(
            "/api/transcribe",
            headers={"X-VaniStream-User": "alice"},
            files={"file": ("a.wav", b"1234", "audio/wav")},
        ).status_code
        for _ in range(3)
    ]
    b_codes = [
        client.post(
            "/api/transcribe",
            headers={"X-VaniStream-User": "bob"},
            files={"file": ("b.wav", b"1234", "audio/wav")},
        ).status_code
        for _ in range(3)
    ]
    assert a_codes == [200, 200, 429]
    assert b_codes == [200, 200, 429]

    # Rotating identities from one IP still hits the 3x IP ceiling (6 allowed total)
    extra = [
        client.post(
            "/api/transcribe",
            headers={"X-VaniStream-User": f"bot_{i}"},
            files={"file": ("c.wav", b"1234", "audio/wav")},
        ).status_code
        for i in range(4)
    ]
    assert extra == [200, 200, 429, 429]


def test_telemetry_and_reports_scoped_per_user_and_scope_all(tmp_path):
    app = _make_app(tmp_path)
    alice = TestClient(app)
    bob = TestClient(app)

    alice.post(
        "/api/synthesize/stream",
        json={"text": "alice prompt", "mode": "flash_only", "direct_script": True},
    )
    bob_resp = bob.post(
        "/api/synthesize/stream",
        json={"text": "bob prompt", "mode": "flash_only", "direct_script": True},
    )
    bob_events = [
        json.loads(line[6:])
        for line in bob_resp.text.splitlines()
        if line.startswith("data: ")
    ]
    bob_done = next(e for e in bob_events if e["event"] == "turn_complete")
    assert bob_done["summary"]["total_turns"] == 1

    t_alice = alice.get("/api/telemetry").json()
    t_bob = bob.get("/api/telemetry").json()
    t_all = alice.get("/api/telemetry?scope=all").json()

    assert t_alice["scope"] == "me"
    assert t_alice["summary"]["total_turns"] == 1
    assert t_alice["events"][0]["user_text"] == "alice prompt"
    assert t_bob["summary"]["total_turns"] == 1
    assert t_bob["events"][0]["user_text"] == "bob prompt"

    assert t_all["scope"] == "all"
    assert t_all["summary"]["total_turns"] == 2
    assert t_all["summary"]["unique_users"] == 2

    md_alice = alice.get("/api/feedback.md").text
    assert f"user={t_alice['user_id']}" in md_alice
    assert "Total turns logged: **1**" in md_alice
    assert "Total turns logged: **2**" in alice.get("/api/feedback.md?scope=all").text

    bundle_alice = alice.get("/api/bug-report.json").json()
    assert bundle_alice["scope"] == f"user={t_alice['user_id']}"
    assert bundle_alice["summary"]["total_turns"] == 1

    assert alice.get("/api/telemetry?scope=invalid").status_code == 400


def test_legacy_telemetry_jsonl_loads_with_default_user_id(tmp_path):
    path = tmp_path / "telemetry.jsonl"
    legacy_row = {
        "turn_id": "old1",
        "timestamp": 1700000000.0,
        "mode": "vanistream",
        "live_api": True,
        "user_text": "legacy turn",
        "language_code": "hi-IN",
        "prism_route": "flash",
        "prism_pro_probability": 0.1,
        "prism_emotion": "neutral",
        "prism_latency_ms": 50.0,
        "llm_latency_ms": 200.0,
        "flash_ttfa_ms": 150.0,
        "pro_ttfa_ms": None,
        "perceived_ttfa_ms": 400.0,
        "total_turn_ms": 800.0,
        "cache_hit_opener": False,
        "cache_hit_pro": False,
        "pro_transport": "skipped",
    }
    path.write_text(json.dumps(legacy_row) + "\n", encoding="utf-8")
    store = TelemetryStore(path)
    events = store.list_events()
    assert len(events) == 1
    assert events[0]["user_id"] == "legacy"
