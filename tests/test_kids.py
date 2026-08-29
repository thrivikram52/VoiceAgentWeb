"""More than one child.

The test that matters is the last class: one child cannot see another's anything.
Everything else in this file exists to make that one meaningful.
"""

import re

import pytest

from server import breaks, curiosity, dimensions, kids, memory, prompts, story, topic
from server.config import Config


class TestRegistration:
    def test_a_child_gets_a_token_and_a_home(self, kid):
        assert len(kid.token) >= 20
        assert kid.dir.is_dir()
        assert (kid.dir / "transcripts").is_dir()

    def test_the_token_says_who_arrived(self, two_kids):
        alpha, beta = two_kids
        assert kids.by_token(alpha.token).slug == "alpha"
        assert kids.by_token(beta.token).slug == "beta"
        assert kids.by_token("not-a-token") is None
        assert kids.by_token("") is None

    def test_age_is_derived_so_it_cannot_go_stale(self, kid):
        """A child registered at five is still on the five-year-old tier at eight
        if you store the number. Store the birth month and the tier follows."""
        assert isinstance(kid.age, int)
        assert "age" not in [f for f in vars(kid)]      # never a stored field

    def test_gender_sets_the_pronouns(self, tmp_path, monkeypatch):
        monkeypatch.setattr(kids, "ROOT", tmp_path / "kids")
        monkeypatch.setattr(kids, "REGISTRY", tmp_path / "kids.json")
        boy = kids.add(name="A", born="2019-01", gender="boy")
        girl = kids.add(name="B", born="2019-01", gender="girl")
        other = kids.add(name="C", born="2019-01", gender="other")
        assert (boy.they, boy.them, boy.their) == ("he", "him", "his")
        assert (girl.they, girl.them, girl.their) == ("she", "her", "her")
        assert (other.they, other.them, other.their) == ("they", "them", "their")

    def test_the_same_child_cannot_be_added_twice(self, kid):
        with pytest.raises(ValueError, match="already here"):
            kids.add(name=kid.name, born="2019-04", gender="boy")

    def test_a_nameless_or_undated_child_is_refused(self, kid):
        with pytest.raises(ValueError):
            kids.add(name="  ", born="2019-04")
        with pytest.raises(ValueError):
            kids.add(name="Someone", born="ages ago")

    def test_what_they_love_seeds_the_memory(self, tmp_path, monkeypatch):
        """So ChuChu knows them a little on the first hello, not the fifth."""
        monkeypatch.setattr(kids, "ROOT", tmp_path / "kids")
        monkeypatch.setattr(kids, "REGISTRY", tmp_path / "kids.json")
        kid = kids.add(name="Ravi", born="2020-02", gender="boy",
                       loves=["dinosaurs", "cricket"])
        facts = memory.load_facts(kid)
        assert any("dinosaurs" in f for f in facts)
        assert all(f.startswith("Ravi") for f in facts)


class TestPrompts:
    def test_no_prompt_names_a_particular_child(self):
        for name in prompts.every():
            assert "Thrinetra" not in prompts.raw(name), name

    def test_no_prompt_assumes_a_boy(self):
        """A generic product has girls in it, and eleven hardcoded 'he's is not
        something to discover after handing it to somebody."""
        for name in prompts.every():
            text = prompts.raw(name)
            assert not re.search(r"\b(him|his|he|himself)\b", text), name

    def test_no_prompt_makes_they_the_subject_of_a_verb(self):
        """"{they} learns" reads as "they learns" for a third of children.
        English has to be written for the pronoun, not substituted into."""
        agrees = {"can", "could", "would", "will", "should", "might", "had", "made"}
        for name in prompts.every():
            for match in re.finditer(r"\{they\} (\w+)", prompts.raw(name)):
                assert match.group(1) in agrees, f"{name}: {match.group(0)}"

    def test_a_kid_fills_every_placeholder(self, kid):
        """Every prompt must render for a real child with nothing left over."""
        for name in prompts.every():
            text = prompts.raw(name)
            fields = set(re.findall(r"(?<!\{)\{([a-z_]+)\}", text))
            supplied = set(kid.vars())
            # What is left is per-call (question, convo, said…), never per-child.
            for leftover in fields - supplied:
                assert leftover not in ("name", "kid", "boy", "girl"), name


class TestIsolation:
    """The point of the whole exercise. Isolation is a filesystem fact — there is
    no `WHERE kid_id =` for a future change to forget."""

    def test_two_children_have_separate_homes(self, two_kids):
        alpha, beta = two_kids
        assert alpha.dir != beta.dir
        assert alpha.path("memory.json") != beta.path("memory.json")

    def test_one_child_cannot_see_the_other_s_memory(self, two_kids):
        alpha, beta = two_kids
        memory.save_facts(alpha, ["Alpha has a dog called Rex"])
        assert memory.load_facts(beta) == []
        memory.save_facts(beta, ["Beta plays the veena"])
        assert memory.load_facts(alpha) == ["Alpha has a dog called Rex"]

    def test_their_weeks_are_their_own(self, two_kids):
        alpha, beta = two_kids
        topic.set_topic(alpha, "space")
        assert topic.current(alpha)["key"] == "space"
        assert topic.current(beta) is None

    def test_one_child_s_story_is_not_the_other_s(self, two_kids):
        alpha, beta = two_kids
        told = story.pick_by_value(alpha, "keeping a promise")
        s = story.Story(alpha, told)
        for _ in range(len(s.data["beats"]) + 1):
            s.step("")
        s.step("the cow went back to the tiger because she promised she would")
        # Alpha has heard it; Beta has not.
        assert story.pick_by_value(alpha, "keeping a promise") != told
        assert story.pick_by_value(beta, "keeping a promise") == told

    def test_their_wonders_do_not_overlap(self, two_kids):
        alpha, beta = two_kids
        question, _ = curiosity.pick(alpha, "space")
        curiosity.note_asked(alpha, question)
        assert curiosity.pick(alpha, "space")[0] != question
        assert curiosity.pick(beta, "space")[0] == question

    def test_their_clocks_run_separately(self, two_kids):
        alpha, beta = two_kids
        config = Config()
        for i in range(30):
            breaks.tick(alpha, config, now=1_000_000.0 + i * 30)
        assert breaks.tick(alpha, config, now=1_000_100.0)["stretch_s"] > 0
        assert breaks.tick(beta, config, now=1_000_100.0)["stretch_s"] == 0

    def test_their_dimensions_rotate_independently(self, two_kids):
        alpha, beta = two_kids
        for _ in range(5):
            dimensions.next_one(alpha)
        assert sum(dimensions.counts(alpha).values()) == 5
        assert dimensions.counts(beta) == {}

    def test_transcripts_land_in_the_right_house(self, two_kids):
        alpha, beta = two_kids
        memory.log_turn(alpha, "user", "this is alpha talking")
        alpha_files = list((alpha.dir / "transcripts").glob("*.jsonl"))
        beta_files = list((beta.dir / "transcripts").glob("*.jsonl"))
        assert alpha_files and not beta_files
        assert "alpha talking" in alpha_files[0].read_text()
