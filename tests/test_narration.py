"""Tests for speech/narration.py: chapters, the chunk check, and the job files."""

import narration as nar
import numpy as np
import pytest

RATE = nar.SAMPLE_RATE


def tone(seconds: float, level: float = 0.25) -> np.ndarray:
    """Return a 16-bit sine tone of the given length and peak level."""
    t = np.arange(int(seconds * RATE)) / RATE
    return (level * 32767 * np.sin(2 * np.pi * 220 * t)).astype(np.int16)


# ---- chapters ----


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Just words.", [("Opening", "Just words.", False)]),
        ("# One\nFirst.\n# Two\nSecond.", [("One", "First.", True), ("Two", "Second.", True)]),
        ("Preface.\n## One\nFirst.", [("Opening", "Preface.", False), ("One", "First.", True)]),
        ("# Empty\n# Real\nBody.", [("Real", "Body.", True)]),
        ("# Title #\nBody.", [("Title", "Body.", True)]),
        (
            "#hashtag is text\n### Deeper\nBody.",
            [("Opening", "#hashtag is text\n### Deeper\nBody.", False)],
        ),
        ("  # indented\nBody.", [("Opening", "# indented\nBody.", False)]),
        ("# Only a heading", []),
    ],
    ids=[
        "no headings",
        "two chapters",
        "text before the first heading",
        "heading without text is dropped",
        "closing hashes trimmed",
        "only one or two hashes followed by a space",
        "indented heading is text",
        "no body",
    ],
)
def test_split_chapters_starts_a_chapter_at_each_heading(text, expected):
    """A line that begins with one or two hashes and a space starts a chapter."""
    chapters = nar.split_chapters(text, "Opening")

    assert [(chapter.title, chapter.body, chapter.headed) for chapter in chapters] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("# Part A\n## One\nFirst.\n## Two\nSecond.", [("One", "Part A"), ("Two", "Part A")]),
        ("# A\n## One\nx.\n# B\n## Two\ny.", [("One", "A"), ("Two", "B")]),
        ("# A\n## One\nx.\n# Epilogue\nz.", [("One", "A"), ("Epilogue", "")]),
        ("Intro.\n# A\n## One\nx.", [("Opening", ""), ("One", "A")]),
        ("## One\nx.\n# Lonely", [("One", "")]),
        ("# Empty\n# Real\nBody.", [("Real", "")]),
    ],
    ids=[
        "chapters share the part",
        "a new part title starts a new part",
        "a heading with text ends the part",
        "text before the part belongs to none",
        "a part title with no chapters is dropped",
        "an empty heading before a heading of its own level is still dropped",
    ],
)
def test_split_chapters_groups_chapters_under_an_empty_part_heading(text, expected):
    """A # heading with no text before a ## heading names the part of the chapters after it."""
    chapters = nar.split_chapters(text, "Opening")

    assert [(chapter.title, chapter.part) for chapter in chapters] == expected


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Short title", "Short title"),
        ("Spaced   out \n title", "Spaced out title"),
        (
            "Chapter 1 Up to the Starting Line: What happened on all the continents?",
            "Chapter 1 Up to the Starting Line",
        ),
        ("Word " * 20, "Word " * 11 + "Word"),
        ("x" * 100, "x" * 60),
        ("Ab: " + "word " * 20, "Ab: word word word word word word word word word word word"),
        (
            "A title of exactly the limit, with a colon: at the end " * 2,
            "A title of exactly the limit, with a colon",
        ),
    ],
    ids=[
        "fits",
        "spaces tidied",
        "subtitle dropped at the colon",
        "cut between words",
        "one long word is cut at the limit",
        "a colon too near the start is not a subtitle",
        "colon found before the limit",
    ],
)
def test_shorten_title_cuts_at_a_subtitle_or_a_word_boundary_within_the_limit(title, expected):
    """A long title ends at a colon or between words, never inside a word."""
    result = nar.shorten_title(title)

    assert result == expected
    assert len(result) <= 60


def test_split_chapters_keeps_every_body_line_in_order():
    """Chapter bodies together contain every line that is not a heading, in order."""
    body = [f"Line {i}." for i in range(30)]
    text = "\n".join(["# A", *body[:10], "## B", *body[10:20], "# C", *body[20:]])

    chapters = nar.split_chapters(text, "Opening")

    assert "\n".join(chapter.body for chapter in chapters).split("\n") == body


# ---- chunk check ----


@pytest.mark.parametrize(
    ("samples", "text", "hit_cap", "reason"),
    [
        (tone(3.0), "x" * 40, False, None),
        (tone(0.1), "x" * 40, False, "too short"),
        (tone(40.0), "x" * 40, False, "too long"),
        (np.zeros(3 * RATE, dtype=np.int16), "x" * 40, False, "silent"),
        (tone(3.0, level=0.0001), "x" * 40, False, "silent"),
        (tone(3.0), "x" * 40, True, "length cap"),
    ],
    ids=[
        "speech of the expected length",
        "stopped early",
        "ran on",
        "digital silence",
        "inaudible",
        "length cap",
    ],
)
def test_check_chunk_rejects_audio_that_does_not_match_the_text(samples, text, hit_cap, reason):
    """Audio far shorter or longer than its text, silent, or at the cap fails the check."""
    result = nar.check_chunk(samples, text, hit_cap=hit_cap)

    assert (result is None) if reason is None else (reason in str(result))


def test_check_chunk_rejects_a_long_silence_inside_speech():
    """A speech chunk with a silence over four seconds fails even when its length is plausible."""
    samples = np.concatenate([tone(5.0), np.zeros(5 * RATE, dtype=np.int16), tone(5.0)])

    result = nar.check_chunk(samples, "x" * 200, hit_cap=False)

    assert result is not None
    assert "silence" in result


def test_check_chunk_accepts_a_natural_pause():
    """A pause of about a second is ordinary speech."""
    samples = np.concatenate([tone(3.0), np.zeros(RATE, dtype=np.int16), tone(3.0)])

    assert nar.check_chunk(samples, "x" * 80, hit_cap=False) is None


def test_length_error_is_zero_at_the_expected_length_and_grows_with_distance():
    """The error is the absolute log ratio, so half and double the length are equally far."""
    text = "x" * 40
    expected = len(text) * nar.SECONDS_PER_CHAR

    assert nar.length_error(tone(expected), text) == pytest.approx(0.0, abs=1e-3)
    assert nar.length_error(tone(expected / 2), text) == pytest.approx(0.693, abs=1e-2)
    assert nar.length_error(tone(expected * 2), text) == pytest.approx(0.693, abs=1e-2)


# ---- job files ----


def make_job(title: str = "Book") -> tuple[dict, list[list[tuple[str, float]]]]:
    """Return a job record and plan with two chapters of two and one chunks."""
    plan = [[("Chapter one.", 0.8), ("More words here.", 0.0)], [("Chapter two.", 0.0)]]
    job = nar.new_job(
        title,
        [("One", plan[0]), ("Two", plan[1])],
        None,
        {"instruction": "", "cfg_scale": 1.0, "seed": 42},
        speak_titles=True,
    )
    return job, plan


def test_new_job_counts_chunks_and_characters_per_chapter():
    """The record's totals are sums of the plan, and nothing is done yet."""
    job, _ = make_job()

    assert job["state"] == "ready"
    assert (job["chunks_total"], job["chars_total"]) == (3, 12 + 16 + 12)
    assert [(c["chunks_total"], c["chars"]) for c in job["chapters"]] == [(2, 28), (1, 12)]
    assert job["chunks_done"] == 0
    assert job["retries"] == 0
    assert [chapter["retries"] for chapter in job["chapters"]] == [[], []]
    assert nar.ID_PATTERN.fullmatch(job["id"])


def test_new_job_records_the_part_of_each_chapter_and_defaults_to_none():
    """Each chapter record carries its part, or an empty string when the job has none."""
    chapters = [("One", [("A.", 0.0)]), ("Two", [("B.", 0.0)])]
    settings = {"instruction": "", "cfg_scale": 1.0, "seed": 42}

    grouped = nar.new_job("Book", chapters, None, settings, True, ["Part A", "Part B"])
    plain = nar.new_job("Book", chapters, None, settings, True)

    assert [chapter["part"] for chapter in grouped["chapters"]] == ["Part A", "Part B"]
    assert [chapter["part"] for chapter in plain["chapters"]] == ["", ""]


def test_job_store_round_trips_a_job_and_its_plan(tmp_path):
    """A created job reads back with the same record and chunk plan."""
    store = nar.JobStore(tmp_path)
    job, plan = make_job()

    store.create(job, plan)

    assert store.job(job["id"]) == job
    assert store.plan(job["id"]) == plan


@pytest.mark.parametrize("job_id", ["", "../../etc", "z" * 32, "0" * 31])
def test_job_store_rejects_ids_that_are_not_32_hex_digits(tmp_path, job_id):
    """Only 32 hex digits name a job, so an id cannot point outside the jobs folder."""
    assert nar.JobStore(tmp_path).job(job_id) is None


def test_job_store_lists_newest_first(tmp_path):
    """Jobs are listed by creation time, newest first."""
    store = nar.JobStore(tmp_path)
    first, plan = make_job("First")
    second, _ = make_job("Second")
    second["created"] = first["created"] + 10
    store.create(first, plan)
    store.create(second, plan)

    assert [job["title"] for job in store.jobs()] == ["Second", "First"]


def test_job_store_chunk_files_are_written_whole_and_cleared_by_chapter(tmp_path):
    """A chunk is stored under its chapter, and clearing one chapter leaves the others."""
    store = nar.JobStore(tmp_path)
    job, plan = make_job()
    store.create(job, plan)

    store.write_chunk(job["id"], 0, 0, b"\x01\x00")
    store.write_chunk(job["id"], 1, 0, b"\x02\x00")
    store.clear_chunks(job["id"], 0)

    assert not store.chunk_path(job["id"], 0, 0).exists()
    assert store.chunk_path(job["id"], 1, 0).read_bytes() == b"\x02\x00"
    assert not list((tmp_path / "jobs" / job["id"] / "chunks").glob("*.part"))


def test_job_store_delete_removes_the_job_and_reports_unknown_ids(tmp_path):
    """Deleting removes the whole folder; a second delete finds nothing."""
    store = nar.JobStore(tmp_path)
    job, plan = make_job()
    store.create(job, plan)

    assert store.delete(job["id"]) is True
    assert not (tmp_path / "jobs" / job["id"]).exists()
    assert store.delete(job["id"]) is False


def test_interrupt_running_marks_only_running_jobs_and_resets_their_chapter(tmp_path):
    """A job left running by a dead supervisor becomes interrupted; others are unchanged."""
    store = nar.JobStore(tmp_path)
    running, plan = make_job("Running")
    running["state"] = "running"
    running["chapters"][0]["state"] = "running"
    done, _ = make_job("Done")
    done["state"] = "done"
    store.create(running, plan)
    store.create(done, plan)

    count = store.interrupt_running()

    assert count == 1
    after = store.job(running["id"])
    assert after is not None
    assert (after["state"], after["chapters"][0]["state"]) == ("interrupted", "pending")
    done_after = store.job(done["id"])
    assert done_after is not None
    assert done_after["state"] == "done"


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("1. You Are Here", True),
        ("I: The Shores of the Cosmic Ocean", True),
        ("CHAPTER 1 UP TO THE STARTING LINE", True),
        ("Chapter Twelve", True),
        ("12 The Last One", True),
        ("Dedication", False),
        ("I Am Here", False),
        ("Introduction", False),
        ("Wanderers: An Introduction", False),
    ],
)
def test_numbered_title_detects_a_chapter_title_that_carries_its_own_number(title, expected):
    """A title that starts with its number needs no generated index in front of it."""
    assert nar.numbered_title(title) is expected


# ---- room tone ----


def test_fill_silence_replaces_digital_silence_with_quiet_room_tone():
    """Exact zeros become noise near -60 dBFS; every other sample and the length are unchanged."""
    speech = (8000 * np.sin(np.arange(4800) * 0.115) + 0.5).astype(np.int16)
    speech[speech == 0] = 1
    pcm = np.concatenate([speech, np.zeros(12000, np.int16), speech]).tobytes()

    filled = np.frombuffer(nar.fill_silence(pcm), np.int16)

    assert len(filled) * 2 == len(pcm)
    assert not (filled == 0).any()
    assert np.array_equal(filled[:4800], speech) and np.array_equal(filled[-4800:], speech)
    tone = filled[4800:-4800].astype(np.float64) / 32768
    assert 20 * np.log10(np.sqrt(np.mean(tone**2))) == pytest.approx(-60, abs=1.5)


def test_fill_silence_returns_audio_without_zeros_unchanged():
    """Audio that has no exact zeros passes through byte for byte."""
    pcm = np.array([5, -3, 7, 1], np.int16).tobytes()

    assert nar.fill_silence(pcm) == pcm


def test_fill_silence_handles_a_single_zero_sample():
    """One isolated zero becomes a small non-zero value."""
    pcm = np.array([500, 0, -500], np.int16).tobytes()

    filled = np.frombuffer(nar.fill_silence(pcm), np.int16)

    assert filled[1] != 0 and abs(int(filled[1])) < 300


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("1. The Most Precious Thing", "Chapter 1. The Most Precious Thing"),
        ("12: Darkness", "Chapter 12: Darkness"),
        ("3) Gamma", "Chapter 3) Gamma"),
        ("7", "Chapter 7"),
        ("1984 and Beyond", "1984 and Beyond"),
        ("100 Years of Change", "100 Years of Change"),
        ("CHAPTER 1 UP TO THE STARTING LINE", "CHAPTER 1 UP TO THE STARTING LINE"),
        ("IV: Heaven and Hell", "IV: Heaven and Hell"),
        ("Dedication", "Dedication"),
    ],
)
def test_spoken_title_puts_chapter_before_a_leading_chapter_number(title, expected):
    """Breeze clips a title's opening number, so a numbered title is read after "Chapter"."""
    assert nar.spoken_title(title) == expected
