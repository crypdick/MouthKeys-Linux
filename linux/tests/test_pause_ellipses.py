import pytest

from mouthkeys.config import Config
from mouthkeys.formatting import format_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("So I think... that we should go", "So I think that we should go"),
        ("So I think … that we should go", "So I think that we should go"),
        ("So I think ...that we should go", "So I think that we should go"),
        ("...and then it stopped...", "and then it stopped"),
        ("Is that right...?", "Is that right?"),
        ("First...\n...second", "First\nsecond"),
        ("cd .. and version 1.2.3.", "cd .. and version 1.2.3."),
        ('He said "wait..." and left', 'He said "wait" and left'),
        ('"...and then" ... "go"', '"and then" "go"'),
        ("Well... (maybe...) yes [... no]", "Well (maybe) yes [no]"),
        ("I was thinking.... Then I left....", "I was thinking. Then I left."),
        ("U.S.... is big, right....?", "U.S. is big, right?"),
        ("a...\r\nb", "a\r\nb"),
        ("a...…b and c ... … d", "a b and c d"),
    ],
)
def test_pause_ellipses_are_removed_by_default(text, expected):
    assert format_text(text, Config()) == expected


def test_spoken_ellipsis_survives_pause_ellipsis_removal():
    text = "Wait... literal three dots then go"
    assert format_text(text, Config(spoken_formatting="on")) == "Wait... then go"


def test_pause_ellipses_can_be_kept():
    assert format_text("Wait... go", Config(remove_pause_ellipses="off")) == "Wait... go"
