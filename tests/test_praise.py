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
