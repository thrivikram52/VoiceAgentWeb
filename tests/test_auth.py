"""Access token gate.

Regression: the gate was first written as @app.middleware("http"), which never
sees scope["type"] == "websocket". Every HTTP test passed while /ws stayed wide
open — and /ws is the route that can write to memory.json, which is fed back into
Jugnu's system prompt. The WebSocket cases below are the point of this file.
"""

import pytest
from fastapi.testclient import TestClient

import server.main as main

TOKEN = "test-token-abc"


@pytest.fixture
def gated():
    original = main.config.access_token
    main.config.access_token = TOKEN
    yield TestClient(main.app)
    main.config.access_token = original


@pytest.fixture
def open_server():
    original = main.config.access_token
    main.config.access_token = ""
    yield TestClient(main.app)
    main.config.access_token = original


class TestHTTPGate:
    def test_no_token_is_rejected(self, gated):
        assert gated.get("/").status_code == 404

    def test_wrong_token_is_rejected(self, gated):
        assert gated.get("/?k=wrong").status_code == 404

    def test_correct_token_is_accepted(self, gated):
        assert gated.get(f"/?k={TOKEN}").status_code == 200

    def test_token_persists_via_cookie(self, gated):
        gated.get(f"/?k={TOKEN}")
        # The home-screen icon opens the bare URL; the cookie must carry it.
        assert gated.get("/").status_code == 200

    def test_404_not_401(self, gated):
        """Don't advertise that something is here to an unauthenticated caller."""
        assert gated.get("/").status_code == 404


class TestWebSocketGate:
    def test_no_token_is_rejected(self, gated):
        with pytest.raises(Exception):
            with gated.websocket_connect("/ws"):
                pass

    def test_wrong_token_is_rejected(self, gated):
        with pytest.raises(Exception):
            with gated.websocket_connect("/ws?k=wrong"):
                pass

    def test_correct_token_is_accepted(self, gated):
        with gated.websocket_connect(f"/ws?k={TOKEN}"):
            pass


class TestGateDisabled:
    def test_empty_token_allows_http(self, open_server):
        assert open_server.get("/").status_code == 200

    def test_empty_token_allows_websocket(self, open_server):
        with open_server.websocket_connect("/ws"):
            pass
