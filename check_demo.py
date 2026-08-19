from unittest.mock import call, patch

import demo


class FakeScreen:
    def __init__(self, keys, height=24, width=80):
        self.keys = iter(keys)
        self.height = height
        self.width = width
        self.nodelay_calls = []
        self.keypad_calls = []
        self.rendered = []
        self.rendered_with_style = []

    def nodelay(self, value):
        self.nodelay_calls.append(value)

    def keypad(self, value):
        self.keypad_calls.append(value)

    def clear(self):
        pass

    def getmaxyx(self):
        return self.height, self.width

    def addstr(self, row, column, text, style=None):
        self.rendered.append((row, column, text))
        self.rendered_with_style.append((row, column, text, style))

    def refresh(self):
        pass

    def getch(self):
        return next(self.keys)


top_suggestion = [("darcy", -1.0), ("day", -2.0)]
assert demo.accept_suggestion("da", top_suggestion) == "darcy "
assert demo.accept_suggestion("da", top_suggestion, 1) == "day "
assert demo.accept_suggestion("mr da", top_suggestion) == "mr darcy "
assert demo.accept_suggestion("hello,da", top_suggestion) == "hello,darcy "
assert demo.accept_suggestion("mr ", top_suggestion) == "mr darcy "
assert demo.accept_suggestion("da", []) == "da"

real_suggestions = demo.engine.suggest("da", n=5)
assert demo.accept_suggestion("da", real_suggestions) == "darcy "

print("Selected-suggestion replacement checks passed.")


screen = FakeScreen([ord("d"), ord("a"), 27])
demo.run_demo.last_key = None

with (
    patch("demo.curses.curs_set") as mocked_curs_set,
    patch.object(
        demo.engine,
        "suggest",
        side_effect=[
            [("darcy", -1.0), ("day", -2.0)],
            [("darcy", -0.5), ("day", -1.5)],
        ],
    ) as mocked_suggest,
    patch(
        "demo.time.time",
        side_effect=[10.0, 10.01, 20.0, 20.02],
    ),
):
    demo.run_demo(screen)

mocked_curs_set.assert_called_once_with(1)
assert screen.nodelay_calls == [False]
assert screen.keypad_calls == [True]
assert mocked_suggest.call_args_list == [
    call("d", n=5),
    call("da", n=5),
]
assert (2, 2, "darcy  (-1.00)") in screen.rendered
assert (2, 2, "darcy  (-0.50)") in screen.rendered
assert (
    2,
    2,
    "darcy  (-0.50)",
    demo.curses.A_REVERSE,
) in screen.rendered_with_style
assert (
    3,
    2,
    "day  (-1.50)",
    demo.curses.A_NORMAL,
) in screen.rendered_with_style
assert (8, 2, "[last suggest: 10ms]") in screen.rendered
assert (8, 2, "[last suggest: 20ms]") in screen.rendered
assert demo.run_demo.last_key == "da"

print("Demo facade integration check passed.")


acceptance_screen = FakeScreen([ord("d"), ord("a"), 10, 27])
demo.run_demo.last_key = None

with (
    patch("demo.curses.curs_set"),
    patch.object(
        demo.engine,
        "suggest",
        side_effect=[
            [("darcy", -1.0)],
            [("darcy", -0.5)],
            [("was", -1.0)],
        ],
    ) as mocked_accept_suggest,
    patch("demo.time.time", return_value=10.0),
):
    demo.run_demo(acceptance_screen)

assert mocked_accept_suggest.call_args_list == [
    call("d", n=5),
    call("da", n=5),
    call("darcy ", n=5),
]
assert (0, 0, "Type: darcy ") in acceptance_screen.rendered
assert demo.run_demo.last_key == "darcy "

print("Demo Enter acceptance check passed.")


arrow_screen = FakeScreen(
    [
        ord("d"),
        ord("a"),
        demo.curses.KEY_UP,
        demo.curses.KEY_DOWN,
        demo.curses.KEY_DOWN,
        demo.curses.KEY_DOWN,
        demo.curses.KEY_UP,
        10,
        27,
    ]
)
demo.run_demo.last_key = None

arrow_suggestions = [
    ("darcy", -0.5),
    ("day", -1.5),
    ("daughter", -2.5),
]

with (
    patch("demo.curses.curs_set"),
    patch.object(
        demo.engine,
        "suggest",
        side_effect=[
            arrow_suggestions,
            arrow_suggestions,
            [("was", -1.0)],
        ],
    ) as mocked_arrow_suggest,
    patch("demo.time.time", return_value=10.0),
):
    demo.run_demo(arrow_screen)

assert mocked_arrow_suggest.call_args_list == [
    call("d", n=5),
    call("da", n=5),
    call("day ", n=5),
]
assert (
    3,
    2,
    "day  (-1.50)",
    demo.curses.A_REVERSE,
) in arrow_screen.rendered_with_style
assert (
    4,
    2,
    "daughter  (-2.50)",
    demo.curses.A_REVERSE,
) in arrow_screen.rendered_with_style
assert (0, 0, "Type: day ") in arrow_screen.rendered
assert demo.run_demo.last_key == "day "

print("Demo arrow-selection check passed.")


empty_input_screen = FakeScreen(
    [ord("d"), demo.curses.KEY_BACKSPACE, 10, 27]
)
demo.run_demo.last_key = None

with (
    patch("demo.curses.curs_set"),
    patch.object(
        demo.engine,
        "suggest",
        return_value=[("darcy", -1.0)],
    ) as mocked_empty_input_suggest,
    patch("demo.time.time", return_value=10.0),
):
    demo.run_demo(empty_input_screen)

mocked_empty_input_suggest.assert_called_once_with("d", n=5)
assert (0, 0, "Type: darcy ") not in empty_input_screen.rendered
assert demo.run_demo.last_key is None

print("Demo empty-input Enter check passed.")


editing_screen = FakeScreen(
    [
        ord("m"),
        demo.curses.KEY_LEFT,
        ord("r"),
        ord(" "),
        demo.curses.KEY_BACKSPACE,
        27,
    ]
)
demo.run_demo.last_key = None

with (
    patch("demo.curses.curs_set"),
    patch.object(
        demo.engine,
        "suggest",
        return_value=[("darcy", -1.0)],
    ) as mocked_editing_suggest,
    patch("demo.time.time", return_value=10.0),
):
    demo.run_demo(editing_screen)

assert mocked_editing_suggest.call_args_list == [
    call("m", n=5),
    call("mr", n=5),
    call("mr ", n=5),
    call("mr", n=5),
]
assert (0, 0, "Type: mr ") in editing_screen.rendered
assert demo.run_demo.last_key == "mr"

print("Demo editing and cache check passed.")

long_text = "abcdefghijk"
assert demo.wrap_input_text(long_text, 10) == [
    "Type:",
    "cdefghijk",
]
assert demo.wrap_input_text("one two three", 10) == [
    "Type: one",
    "two three",
]
assert demo.wrap_input_text("darcy ", 80) == ["Type: darcy "]

narrow_screen = FakeScreen(
    [ord(ch) for ch in long_text] + [27],
    width=10,
)
demo.run_demo.last_key = None

with (
    patch("demo.curses.curs_set"),
    patch.object(demo.engine, "suggest", return_value=[]),
    patch("demo.time.time", return_value=10.0),
):
    demo.run_demo(narrow_screen)

assert (0, 0, "Type:") in narrow_screen.rendered
assert (1, 0, "cdefghijk") in narrow_screen.rendered
assert all(
    len(text) <= 9
    for _, _, text in narrow_screen.rendered
)

print("Demo input-wrapping check passed.")
