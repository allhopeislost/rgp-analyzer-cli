"""Pass names out of the markers a RADV capture carries in its stream.

RADV writes a marker as words to two registers in turn: the first word of a marker always goes to user data
register 2, the second to register 3, the third to register 2 again. The labels an application sets
(``vkCmdBeginDebugUtilsLabelEXT``) stand between the draws in the order of the frame.

A shader gets its name from the program registers that were set at the time of a draw. The hash in a pipeline bind
marker would not do: several code objects of a capture can carry the same one.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from .marker_scan import EVENT_TYPE_NAMES

EVENT = 0
CB_START = 1
CB_END = 2
BARRIER_START = 3
BARRIER_END = 4
USER_EVENT = 5
LAYOUT_TRANSITION = 9
BIND_PIPELINE = 12

_FIXED_WORDS = {
    EVENT: 3,
    CB_START: 4,
    CB_END: 3,
    BARRIER_START: 2,
    BARRIER_END: 2,
    LAYOUT_TRANSITION: 2,
    BIND_PIPELINE: 3,
}
_EVENT_WORDS_WITH_SIZE = 6  # a dispatch also tells its size
_EVENT_HAS_SIZE = 1 << 31

_LABEL_POP = 1
_LABEL_PUSH = 2
_LONGEST_LABEL = 1024

_DRAWS = frozenset({*range(0, 6), 27, 28, 41, 42, 43})
_DISPATCHES = frozenset({6, 7})

GRAPHICS = "graphics"
COMPUTE = "compute"
_COMPUTE_STAGE = 2


def _marker_words(first: int, second: int | None) -> int | None:
    """How many words the marker has; None when the second word is needed to tell."""
    identifier = first & 0xF
    if identifier == EVENT:
        return _EVENT_WORDS_WITH_SIZE if first & _EVENT_HAS_SIZE else _FIXED_WORDS[EVENT]
    if identifier == USER_EVENT:
        if (first >> 12) & 0xFF == _LABEL_POP:
            return 1
        if second is None:
            return None
        return 2 + (min(second, _LONGEST_LABEL) + 3) // 4
    return _FIXED_WORDS.get(identifier, 1)


class MarkerReader:
    """Puts register writes together to markers."""

    def __init__(self) -> None:
        self._words: list[int] = []

    def feed(self, register: int, value: int) -> list[int] | None:
        """Take a write to user data register 2 or 3; returns the words of a marker once it is whole."""
        if register != 2 + len(self._words) % 2:
            self._words = []  # a write is missing: begin again at the next marker
            if register != 2:
                return None
        self._words.append(value)
        words = self._words
        if _marker_words(words[0], words[1] if len(words) > 1 else None) != len(words):
            return None
        self._words = []
        return words


def _label(words: list[int]) -> str:
    raw = b"".join(word.to_bytes(4, "little") for word in words[2:])[: words[1]]
    text = raw.split(b"\0", 1)[0].decode("utf-8", errors="replace")
    return "".join(character for character in text if character.isprintable())


def passes_by_program(writes: Iterable[tuple[str, int, int]]) -> dict[int, Counter[str]]:
    """For each shader, by entry address: the labels it was drawn or dispatched under, with the number of times.

    ``writes`` holds, in the order of the stream, ``("marker", register 2 or 3, value)`` and
    ``("program", stage, entry address)``, with the stage as in ``native/sqtt_hot``: 2 is compute.
    Address 0 is a shader the capture does not hold; its draws name nobody.

    Labels inside each other are joined with `` / ``; work outside any label counts under an empty name. Shaders of
    the driver itself, which copy or clear for the application, get the command behind the label.
    """
    passes: dict[int, Counter[str]] = {}
    labels: list[str] = []
    programs: dict[str, dict[int, int]] = {GRAPHICS: {}, COMPUTE: {}}
    bound_by_application = False
    of_the_driver: str | None = None  # where the driver put a shader of its own
    reader = MarkerReader()

    for source, number, value in writes:
        if source == "program":
            point = COMPUTE if number == _COMPUTE_STAGE else GRAPHICS
            programs[point][number] = value
            if not bound_by_application:
                of_the_driver = point
            continue
        words = reader.feed(number, value)
        if words is None:
            continue
        identifier = words[0] & 0xF
        if identifier == USER_EVENT:
            kind = (words[0] >> 12) & 0xFF
            if kind == _LABEL_PUSH:
                labels.append(_label(words))
            elif kind == _LABEL_POP and labels:
                labels.pop()
        elif identifier == BIND_PIPELINE:
            bound_by_application = True
            of_the_driver = None
        elif identifier == EVENT:
            event = words[0] >> 7 & 0xFFFFFF
            name = " / ".join(labels)
            point = GRAPHICS if event in _DRAWS else COMPUTE if event in _DISPATCHES else None
            if point is None:
                point = of_the_driver
                command = EVENT_TYPE_NAMES.get(event, f"event {event}").removeprefix("Event").removeprefix("Cmd")
                name = f"{name} [driver: {command}]".lstrip()
            else:
                of_the_driver = None
            bound_by_application = False
            for program in filter(None, programs[point].values() if point else ()):
                passes.setdefault(program, Counter())[name] += 1
    return passes
