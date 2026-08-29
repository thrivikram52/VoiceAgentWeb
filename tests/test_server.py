"""Smoke test — verify server starts and serves frontend."""

import pytest
from fastapi.testclient import TestClient

from server.main import app


class TestServerSmoke:
    def test_frontend_served(self):
        """Verify the frontend index.html is served at /."""
        client = TestClient(app)
        resp = client.get("/")
        assert resp.status_code == 200
        # Assert on structure, not the character's name — the name has changed
        # twice already and each rename broke this test for no real reason.
        assert 'id="conversation"' in resp.text
        assert 'id="mic-btn"' in resp.text

    def test_the_kid_screen_cannot_switch_the_voice_engine(self):
        """It could, from a picker behind the gear on the phone. It got tapped, the
        engine swapped to XTTS globally, and ChuChu went silent for the evening.
        Voice selection is a server-side config decision, not a control that sits
        one tap away from a 7-year-old."""
        page = TestClient(app).get("/").text
        assert 'id="tts-model"' not in page
        assert "/api/tts/load" not in TestClient(app).get("/js/app.js").text

    def test_page_loads_every_script_it_depends_on(self):
        """app.js uses AudioManager and VoiceWebSocket as globals, so all three
        <script> tags must be present. A UI rewrite once dropped the first two:
        the page rendered perfectly and ignored every tap, and a screenshot could
        not tell the difference. Nothing else catches this."""
        page = TestClient(app).get("/").text
        for script in ("/js/audio.js", "/js/websocket.js", "/js/app.js"):
            # Served with a ?v= stamp, so match the path rather than the tag.
            assert f'src="{script}?v=' in page, f"{script} is not loaded by index.html"

    def test_manifest_is_fetched_with_credentials(self):
        """The manifest link is a no-credentials fetch by default, so TokenGate
        404s it and Add to Home Screen silently loses its name, icon and
        standalone display."""
        page = TestClient(app).get("/").text
        assert 'rel="manifest"' in page
        assert 'crossorigin="use-credentials"' in page

    def test_parent_page_can_get_back(self):
        """Installed, there is no browser back button — this link is the only way
        out of the digest."""
        assert 'href="/"' in TestClient(app).get("/parent").text

    def test_websocket_connects(self):
        """Verify WebSocket endpoint accepts connections."""
        client = TestClient(app)
        with client.websocket_connect("/ws") as ws:
            data = ws.receive_json()
            assert data["type"] == "state"
            assert data["state"] == "LISTENING"

    def test_assets_are_versioned_so_a_stale_copy_cannot_survive(self):
        """Cache-Control: no-store was not enough. Chrome ran a stale
        websocket.js in a brand-new tab with the header set and the file changed
        on disk — the new method was simply absent from the class at runtime, and
        the same thing had already cost an evening with CSS on the phone. A
        changed URL is the only invalidation a browser cannot ignore."""
        page = TestClient(app).get("/").text
        for asset in ("/js/audio.js", "/js/websocket.js", "/js/app.js",
                      "/css/style.css"):
            assert f'{asset}?v=' in page, f"{asset} is not cache-busted"

    def test_the_parent_can_read_and_correct_what_chuchu_remembers(self, kid, monkeypatch):
        """The one thing on the digest a parent can ACT on.

        This test used to swap `main.config.memory_path` for a temp file and put
        it back afterwards. It wrote "a real fact" into the REAL memory.json and
        destroyed twelve months of things ChuChu knew about a child — recovered
        from git, which it should never have needed to be. Global state swapped
        and restored is not isolation. The `kid` fixture is: there is no path
        from a test to a real child's file at all.
        """
        import server.kids as kids_mod
        import server.main as main
        monkeypatch.setattr(main.kids, "load", lambda: [kid])
        client = TestClient(main.app)

        client.put(f"/api/memory?kid={kid.slug}", json={"facts": [
            "Test Child has an uncle called Dríl",
            "Test Child loves dinosaurs",
        ]})
        assert len(client.get(f"/api/memory?kid={kid.slug}").json()["facts"]) == 2

        # The parent deletes the misheard one and fixes the other.
        client.put(f"/api/memory?kid={kid.slug}",
                   json={"facts": ["Test Child loves dinosaurs and sharks"]})
        assert client.get(f"/api/memory?kid={kid.slug}").json()["facts"] == [
            "Test Child loves dinosaurs and sharks"
        ]

        # Junk in the request must not become junk in a child's head.
        client.put(f"/api/memory?kid={kid.slug}",
                   json={"facts": ["ok", "", None, 42, "  a real fact  ", "a real fact"]})
        assert client.get(f"/api/memory?kid={kid.slug}").json()["facts"] == ["a real fact"]

        assert client.put(f"/api/memory?kid={kid.slug}",
                          json={"facts": "nope"}).status_code == 400
