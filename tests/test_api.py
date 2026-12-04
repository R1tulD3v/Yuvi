"""HTTP API: auth/RBAC, idempotency/conflict semantics, input validation, headers, metrics."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from tests.conftest import make_call, utc

INGEST = "ingest-key-0123456789abcdef"
REVIEW = "review-key-0123456789abcdef"


@pytest.fixture()
def client(model_path, tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_API_KEYS", f"{INGEST}:ingest,{REVIEW}:reviewer")
    from voiceguard.api.app import create_app
    app = create_app(db_path=str(tmp_path / "api.db"), model_path=str(model_path), rate_per_s=1000, burst=1000)
    with TestClient(app) as c:
        yield c


H_IN = {"X-API-Key": INGEST}
H_RV = {"X-API-Key": REVIEW}


def test_auth_required_and_roles_enforced(client):
    body = make_call()
    assert client.post("/v1/audits", json=body).status_code == 401
    assert client.post("/v1/audits", json=body, headers={"X-API-Key": "wrong-key-0123456789"}).status_code == 401
    assert client.post("/v1/audits", json=body, headers=H_RV).status_code == 403  # reviewer cannot ingest
    assert client.get("/v1/stats", headers=H_IN).status_code == 403  # ingest cannot read
    assert client.get("/v1/stats").status_code == 401
    assert client.get("/healthz").status_code == 200


def test_ingest_then_read_back(client):
    call = make_call([("customer", "Okay."), ("agent", "You are such an idiot.")], call_id="api-1")
    r = client.post("/v1/audits", json=call, headers=H_IN)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["verdict"] == "VIOLATION"
    assert "P09" in {v["policy_id"] for v in body["violations"]}
    got = client.get("/v1/audits/api-1", headers=H_RV)
    assert got.status_code == 200 and got.json()["verdict"] == "VIOLATION"
    v = client.get("/v1/violations", params={"policy_id": "P09"}, headers=H_RV).json()
    assert any(i["call_id"] == "api-1" for i in v["items"])
    assert client.get("/v1/audits/missing", headers=H_RV).status_code == 404


def test_replay_is_idempotent_and_conflict_is_409(client):
    call = make_call(call_id="api-2")
    first = client.post("/v1/audits", json=call, headers=H_IN)
    again = client.post("/v1/audits", json=call, headers=H_IN)
    assert first.status_code == 201
    assert again.status_code == 200 and again.headers.get("Idempotent-Replay") == "true"
    assert again.json()["verdict"] == first.json()["verdict"]
    changed = make_call(call_id="api-2", dnc=True)
    assert client.post("/v1/audits", json=changed, headers=H_IN).status_code == 409
    stats = client.get("/v1/stats", headers=H_RV).json()
    assert stats["calls_audited"] == 1 and stats["conflicts"] == 1


def test_frequency_cap_across_requests(client):
    codes = []
    for i, hh in enumerate(["09:00", "10:00", "11:00", "12:00"]):
        r = client.post("/v1/audits", json=make_call(call_id=f"fq-{i}", started_at=utc(hh), ended_at=utc(hh[:3] + "04")),
                        headers=H_IN)
        codes.append("P02" in {v["policy_id"] for v in r.json()["violations"]})
    assert codes == [False, False, False, True]


@pytest.mark.parametrize("mutate", [
    lambda c: c.update(borrower_timezone="Not/AZone"),
    lambda c: c.update(started_at="2026-11-03T05:30:00"),  # naive timestamp
    lambda c: c.update(call_id="../../etc/passwd"),
    lambda c: c.update(evil=True),
    lambda c: c["turns"][0].update(text="x" * 5000),
])
def test_invalid_payloads_rejected_422(client, mutate):
    call = make_call(call_id="bad-1")
    mutate(call)
    assert client.post("/v1/audits", json=call, headers=H_IN).status_code == 422


def test_body_size_limit(client):
    big = json.dumps({"pad": "x" * 1_100_000})
    r = client.post("/v1/audits", content=big, headers={**H_IN, "Content-Type": "application/json"})
    assert r.status_code == 413


def test_query_params_validated(client):
    assert client.get("/v1/violations", params={"policy_id": "P09' OR 1=1--"}, headers=H_RV).status_code == 422
    assert client.get("/v1/violations", params={"limit": 100000}, headers=H_RV).status_code == 422


def test_security_headers_and_dashboard(client):
    r = client.get("/")
    assert r.status_code == 200
    csp = r.headers["Content-Security-Policy"]
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp
    assert r.headers["X-Frame-Options"] == "DENY"
    assert "<script src=" in r.text and "onclick" not in r.text
    js = client.get("/static/app.js").text
    assert "innerHTML" not in js.replace("never innerHTML", "")


def test_metrics_exposed_without_pii(client):
    from voiceguard.pii import verhoeff_check_digit
    body = "23456789012"
    aadhaar = body + verhoeff_check_digit(body)
    call = make_call([("agent", f"Your Aadhaar is {aadhaar[:4]} {aadhaar[4:8]} {aadhaar[8:]}.")], call_id="pii-1")
    r = client.post("/v1/audits", json=call, headers=H_IN)
    assert "P05" in {v["policy_id"] for v in r.json()["violations"]}
    assert aadhaar not in r.text.replace(" ", "")
    m = client.get("/metrics").text
    assert 'voiceguard_violations_total{policy="P05"} 1' in m
    assert aadhaar not in m


def test_rate_limit(model_path, tmp_path, monkeypatch):
    monkeypatch.setenv("VOICEGUARD_API_KEYS", f"{REVIEW}:reviewer")
    from voiceguard.api.app import create_app
    app = create_app(db_path=str(tmp_path / "rl.db"), model_path=str(model_path), rate_per_s=0.001, burst=3)
    with TestClient(app) as c:
        codes = [c.get("/v1/stats", headers=H_RV).status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and codes[3:] == [429, 429]


def test_keyring_rejects_weak_keys(monkeypatch):
    from voiceguard.api.security import KeyRing
    with pytest.raises(ValueError):
        KeyRing("short:ingest")
    with pytest.raises(ValueError):
        KeyRing("a-long-enough-key-123:superuser")
