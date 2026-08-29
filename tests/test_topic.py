"""The week's topic, and the objective it sets.

The objective is the PARENT's choice, never the app's: every session opens on a
question from the topic they picked out of the ten.
"""

import pytest

from server import topic


@pytest.fixture
def clean(tmp_path, monkeypatch):
    monkeypatch.setattr(topic, "STATE", str(tmp_path / "topic.json"))


class TestQuestions:
    def test_every_topic_can_open_a_conversation(self):
        """A topic with no questions is a topic that cannot start a session."""
        assert set(topic.QUESTIONS) == set(topic.CATALOGUE)
        for key, qs in topic.QUESTIONS.items():
            assert len(qs) >= 5, key

    def test_none_of_them_is_a_test(self):
        """Every one must be answerable with an opinion or a guess. "Did you know
        X?" is a closed quiz question and is how a conversation becomes homework
        — the model generated exactly that when it was allowed to invent them."""
        for key, qs in topic.QUESTIONS.items():
            for q in qs:
                assert not q.lower().startswith("did you know"), f"{key}: {q}"
                assert len(q.split()) >= 5, f"{key}: {q}"

    def test_it_works_through_the_pool_before_repeating(self, clean):
        used = []
        for _ in range(len(topic.QUESTIONS["space"])):
            q = topic.question_for("space", used)
            assert q not in used
            used.append(q)
        # Exhausted: comes back round rather than returning nothing.
        assert topic.question_for("space", used) in topic.QUESTIONS["space"]

    def test_an_unknown_topic_asks_nothing_rather_than_crashing(self):
        assert topic.question_for("nonsense", []) == ""


class TestCovered:
    def test_it_remembers_what_it_opened_with(self, clean):
        topic.set_topic("ocean")
        topic.note_covered("how do you think fish sleep")
        assert "how do you think fish sleep" in topic.covered()

    def test_a_new_topic_starts_with_a_clean_slate(self, clean):
        topic.set_topic("ocean")
        topic.note_covered("how do you think fish sleep")
        topic.set_topic("space")
        assert topic.covered() == []

    def test_nothing_is_recorded_when_no_topic_is_set(self, clean):
        topic.note_covered("something")
        assert topic.covered() == []
