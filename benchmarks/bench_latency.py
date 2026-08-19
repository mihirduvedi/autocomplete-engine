import statistics
import sys
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from engine import AutocompleteEngine


engine = AutocompleteEngine(candidate_limit=50)

sentences = [
    "mr darcy was very proud",
    "elizabeth could not help",
    "she was the most beautiful",
    "it is a truth universally",
]


def call(typed):
    return engine.suggest(typed, n=5)


def print_summary(label, timings):
    ordered_timings = sorted(timings)
    print(label)
    print(f"  calls:  {len(timings)}")
    print(f"  min:    {ordered_timings[0]:.1f} ms")
    print(f"  median: {statistics.median(ordered_timings):.1f} ms")
    print(f"  mean:   {statistics.mean(ordered_timings):.1f} ms")
    print(
        "  p95:    "
        f"{ordered_timings[int(len(ordered_timings) * 0.95)]:.1f} ms"
    )
    print(f"  max:    {ordered_timings[-1]:.1f} ms")


# Warm up lazy initialization and caches before measuring keystrokes.
for _ in range(5):
    call("mr darcy was very pr")

keystroke_timings = []
for sentence in sentences:
    typed = ""
    for character in sentence:
        typed += character
        start = time.perf_counter()
        call(typed)
        keystroke_timings.append(
            (time.perf_counter() - start) * 1000
        )

print_summary("Per-keystroke latency", keystroke_timings)

accepted_text = "little "
acceptance_timings = []
for _ in range(200):
    start = time.perf_counter()
    suggestions = call(accepted_text)
    acceptance_timings.append(
        (time.perf_counter() - start) * 1000
    )
    accepted_text += f"{suggestions[0][0]} "

print_summary("Long-session acceptance latency", acceptance_timings)
print(
    "  first 25 mean: "
    f"{statistics.mean(acceptance_timings[:25]):.1f} ms"
)
print(
    "  last 25 mean:  "
    f"{statistics.mean(acceptance_timings[-25:]):.1f} ms"
)
