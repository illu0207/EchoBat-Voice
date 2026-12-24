"""Store the SUS and sound-game survey separately from recorded session data."""

import json
from pathlib import Path


def sus(answers):
    if len(answers) != 10 or any(answer not in range(1, 6) for answer in answers):
        raise ValueError("SUS needs ten integer responses from 1 to 5.")
    return 2.5*sum(value-1 if i % 2 == 0 else 5-value for i, value in enumerate(answers))


def submit(folder, session, answers, sound_items, round_number):
    if not session.isalnum() or not (folder/"sessions"/f"{session}.json").is_file():
        raise ValueError("Choose an existing alphanumeric session ID.")
    if len(sound_items) != 3 or any(x not in range(1, 6) for x in sound_items):
        raise ValueError("Supply the three game answers from 1 to 5.")
    if round_number not in (1, 2):
        raise ValueError("Study round must be 1 or 2.")
    record = {"session": session, "sus": sus(answers), "answers": answers,
              "sound_items": sound_items, "round": round_number}
    with (Path(folder)/"surveys.jsonl").open("a", encoding="utf-8") as output:
        output.write(json.dumps(record)+"\n")
    return record
