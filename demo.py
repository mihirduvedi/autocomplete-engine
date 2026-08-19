import curses
import string
import textwrap
import time

from engine import AutocompleteEngine

engine = AutocompleteEngine()

MAX_DISPLAYED_SUGGESTIONS = 5
RESERVED_OUTPUT_ROWS = MAX_DISPLAYED_SUGGESTIONS + 3


def wrap_input_text(typed, terminal_width):
    """Wrap complete words while keeping the active text within the terminal."""
    usable_width = max(1, terminal_width - 1)
    display_text = f"Type: {typed}"
    content_without_trailing_spaces = display_text.rstrip(" ")
    trailing_spaces = display_text[len(content_without_trailing_spaces):]

    wrapped_lines = textwrap.wrap(
        content_without_trailing_spaces,
        width=usable_width,
        expand_tabs=False,
        replace_whitespace=False,
        drop_whitespace=True,
        break_long_words=False,
        break_on_hyphens=False,
    ) or [""]

    wrapped_lines = [
        line if len(line) <= usable_width else line[-usable_width:]
        for line in wrapped_lines
    ]

    while trailing_spaces:
        available_width = usable_width - len(wrapped_lines[-1])
        if available_width == 0:
            wrapped_lines.append("")
            available_width = usable_width

        spaces_to_add = min(available_width, len(trailing_spaces))
        wrapped_lines[-1] += trailing_spaces[:spaces_to_add]
        trailing_spaces = trailing_spaces[spaces_to_add:]

    return wrapped_lines


def accept_suggestion(typed, suggestions, selected_index=0):
    """Replace the unfinished word with the selected suggestion and add a space."""
    if not suggestions:
        return typed

    selected_word, _ = suggestions[selected_index]
    word_start = len(typed)

    while word_start > 0:
        previous_character = typed[word_start - 1]
        if previous_character.isspace() or previous_character in string.punctuation:
            break
        word_start -= 1

    return f"{typed[:word_start]}{selected_word} "


# --- Demo render loop ---
def run_demo(stdscr):
    curses.curs_set(1)
    stdscr.nodelay(False)
    stdscr.keypad(True)

    typed = ""  # everything typed so far, raw, as it appears on screen
    last_suggestions = []  # cache from the most recent engine.suggest call
    selected_index = 0

    while True:
        stdscr.clear()
        height, width = stdscr.getmaxyx()

        wrapped_input = wrap_input_text(typed, width)
        input_row_capacity = max(1, height - RESERVED_OUTPUT_ROWS)
        visible_input = wrapped_input[-input_row_capacity:]

        for row, line in enumerate(visible_input):
            stdscr.addstr(row, 0, line)

        suggestion_start_row = len(visible_input) + 1

        if typed:
            # Only ask the engine again when the typed text changes. This
            # preserves per-keystroke updates while avoiding repeated work
            # during redundant repaints or no-op key events.
            cache_key = typed
            if cache_key != run_demo.last_key:
                # Time the public facade call so perceived latency can be
                # compared with the actual end-to-end ranking time.
                start = time.time()
                last_suggestions = engine.suggest(typed, n=5)
                selected_index = 0
                elapsed = time.time() - start
                run_demo.last_key = cache_key
                run_demo.last_elapsed = elapsed

            for i, (word, score) in enumerate(last_suggestions):
                suggestion_row = suggestion_start_row + i
                if suggestion_row >= height:
                    break

                style = curses.A_REVERSE if i == selected_index else curses.A_NORMAL
                suggestion_text = f"{word}  ({score:.2f})"
                stdscr.addstr(
                    suggestion_row,
                    2,
                    suggestion_text[:max(0, width - 3)],
                    style,
                )

            if hasattr(run_demo, "last_elapsed"):
                elapsed_ms = run_demo.last_elapsed * 1000
                timing_row = (
                    suggestion_start_row
                    + MAX_DISPLAYED_SUGGESTIONS
                    + 1
                )
                if timing_row < height:
                    timing_text = f"[last suggest: {elapsed_ms:.0f}ms]"
                    stdscr.addstr(
                        timing_row,
                        2,
                        timing_text[:max(0, width - 3)],
                    )
        else:
            run_demo.last_key = None
            last_suggestions = []
            selected_index = 0

        stdscr.refresh()

        ch = stdscr.getch()
        if ch == 27:  # ESC to quit
            break
        elif ch in (curses.KEY_BACKSPACE, 127, 8):
            typed = typed[:-1]
        elif ch == curses.KEY_UP and last_suggestions:
            selected_index = max(0, selected_index - 1)
        elif ch == curses.KEY_DOWN and last_suggestions:
            selected_index = min(len(last_suggestions) - 1, selected_index + 1)
        elif ch in (curses.KEY_ENTER, 10, 13):
            typed = accept_suggestion(
                typed,
                last_suggestions,
                selected_index,
            )
        elif ch == ord(" "):
            typed += " "
        elif 32 <= ch <= 126:
            typed += chr(ch)


run_demo.last_key = None

if __name__ == "__main__":
    curses.wrapper(run_demo)
