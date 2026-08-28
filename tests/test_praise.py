"""When the screen should celebrate.

Two failure modes, and they are not symmetrical. Missing a good answer costs a
moment of delight. Firing on everything costs the mechanic entirely — a child
works out inside a day that the hearts mean nothing, and then they mean nothing
for the good answers too.
"""

from server import praise


class TestEarned:
    def test_a_real_explanation_celebrated(self):
        assert praise.earned(
            "the sun makes the water go up and it turns into clouds",
            "Wow! I never knew that! You are so clever.",
        )

    def test_chuchu_merely_being_friendly_is_not_praise(self):
        assert not praise.earned(
            "I played football at school today with my friends",
            "That sounds fun! Did you score any goals?",
        )

    def test_hello_is_not_an_achievement(self):
        """The guard that keeps the hearts meaning something: he has to have
        actually said something before being congratulated for it."""
        assert not praise.earned("hi chuchu", "Wow! Hello!")

    def test_getting_it_right_counts(self):
        assert praise.earned(
            "no it was the crow not the parrot",
            "You are right! I got it wrong again.",
        )

    def test_teaching_chuchu_counts(self):
        assert praise.earned(
            "a baby squirrel is called a kit or a kitten",
            "You taught me something! I did not know that at all.",
        )

    def test_an_empty_turn_is_safe(self):
        assert not praise.earned("", "")


class TestAnsweringAQuestion:
    """During a story the beats are fixed text and never say "wow", so reading
    ChuChu's delight found nothing — the hearts stopped appearing exactly when
    the interaction got good."""

    BEAT = ("So he looked around, and he saw little pebbles lying on the ground. "
            "Ooh! What do you think he did with the pebbles?")

    def test_a_real_answer_is_celebrated(self):
        assert praise.answered("i think he puts the stones in the pot", self.BEAT)

    def test_a_grunt_is_not(self):
        assert not praise.answered("dunno", self.BEAT)

    def test_nothing_fires_when_no_question_was_asked(self):
        """He has to have been asked something. Celebrating a sentence nobody
        invited is how the hearts stop meaning anything."""
        beat = "He dropped them in the pot, one by one by one!"
        assert not praise.answered("that is so funny chuchu", beat)

    def test_a_wrong_answer_is_still_celebrated(self):
        """Deliberate. This is a thumbs-up in a meeting, not a mark — he is being
        thanked for thinking, and the next beat tells him what really happened."""
        assert praise.answered("i think he flew away and gave up", self.BEAT)
