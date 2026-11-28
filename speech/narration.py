"""Narration jobs for the speech supervisor: chapters, a checkpointed plan, and a quality gate.

A job turns long text (a paper or a book) into one audio file per chapter. The text is
split into chunks Breeze can speak in one request, and every finished chunk is written to
disk. A job stopped by a restart, an unload, or a crash resumes at the first chunk that has
no file. When all chunks of a chapter exist they are joined into a library output and the
chunk files are deleted.

This module contains the parts that need no GPU: chapter parsing, the check that rejects a
bad chunk, and the job files. The supervisor runs the jobs.
"""

import json
import math
import re
import secrets
import shutil
import time
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

SAMPLE_RATE = 24000
ID_PATTERN = re.compile(r"[0-9a-f]{32}")
HEADING = re.compile(r"^(#{1,2})[ \t]+(\S.*?)[ \t]*#*[ \t]*$")
MAX_JOB_CHARS = 2_000_000
MAX_CHAPTERS = 500

# Chunk check limits, from the measured pace of 0.075 s per character (88 to 139 words per minute)
SECONDS_PER_CHAR = 0.075
MIN_LENGTH_RATIO = 0.4
MAX_LENGTH_RATIO = 2.5
MIN_RMS_DB = -50.0
QUIET_FRAME_DB = -55.0
MAX_QUIET_SECONDS = 4.0
FRAME_SECONDS = 0.05
# Room tone level, about the noise floor of Breeze's own quiet passages
ROOM_TONE_DB = -60.0

STATES = ("ready", "running", "paused", "interrupted", "failed", "done")


def write_json(path: Path, data: dict[str, Any]) -> None:
    """Write JSON beside its final path, then rename it into place so readers see all or none."""
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(data, indent=1))
    partial.replace(path)


def read_json(path: Path) -> dict[str, Any] | None:
    """Return the JSON object stored at ``path``, or None when it is missing or unreadable."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


class Chapter(NamedTuple):
    """One chapter of the text: its title, body, whether a heading started it, and its part."""

    title: str
    body: str
    headed: bool
    part: str = ""


def split_chapters(text: str, default_title: str) -> list[Chapter]:
    r"""Cut text into chapters at lines that start with ``#`` or ``##``.

    Text before the first heading becomes a chapter called ``default_title``. A heading
    with no text after it is dropped, and text with no headings is one chapter.

    A ``#`` heading with no text that is followed directly by a ``##`` heading is a part
    title instead: the chapters after it belong to that part until the next part title or a
    ``#`` heading that has text of its own.

    Parameters
    ----------
    text : str
        Text to narrate, with ``# Title`` lines starting chapters.
    default_title : str
        Title for text that comes before any heading, or for text with no headings.

    Returns
    -------
    list of Chapter
        Each chapter in order; ``headed`` is False for the text before the first heading,
        and ``part`` is the title of the part it belongs to, or empty.

    Examples
    --------
    >>> chapters = split_chapters("Intro words.\n# One\nFirst.\n## Two\nSecond.", "Opening")
    >>> [(chapter.title, chapter.headed) for chapter in chapters]
    [('Opening', False), ('One', True), ('Two', True)]
    >>> chapters = split_chapters("# Part A\n## One\nFirst.\n## Two\nSecond.", "Opening")
    >>> [(chapter.title, chapter.part) for chapter in chapters]
    [('One', 'Part A'), ('Two', 'Part A')]
    """
    found: list[tuple[int, str, list[str]]] = [(0, default_title, [])]
    for line in text.splitlines():
        match = HEADING.match(line)
        if match:
            found.append((len(match.group(1)), match.group(2), []))
        else:
            found[-1][2].append(line)

    # Read an empty ``#`` heading before a ``##`` heading as a part title, the rest as chapters
    chapters: list[Chapter] = []
    part = ""
    for index, (level, title, lines) in enumerate(found):
        body = "\n".join(lines).strip()
        before_chapter = index + 1 < len(found) and found[index + 1][0] == 2
        if level == 1 and not body and before_chapter:
            part = title
        elif body:
            part = "" if level < 2 else part
            chapters.append(Chapter(title, body, level > 0, part))
    return chapters


def shorten_title(title: str, limit: int = 60) -> str:
    """Return a title of at most ``limit`` characters, cut at a subtitle colon or between words.

    A cut at ``limit`` characters can stop in the middle of a word, which narration then
    reads aloud. A title that fits is returned as written, with its spaces tidied.

    Examples
    --------
    >>> shorten_title("Chapter 1 Up to the Starting Line: What happened on all the continents?")
    'Chapter 1 Up to the Starting Line'
    >>> shorten_title("An unusually long title with no subtitle that runs on and on and on and on")
    'An unusually long title with no subtitle that runs on and on'
    >>> shorten_title("Short:  fits")
    'Short: fits'
    """
    title = re.sub(r"\s+", " ", title).strip()
    if len(title) <= limit:
        return title
    colon = title.rfind(":", 8, limit)
    space = title.rfind(" ", 0, limit + 1)
    cut = colon if colon > 0 else space if space > 0 else limit
    return title[:cut].rstrip(" ,;:-")


NUMBERED_TITLE = re.compile(
    r"(?:(?i:chapter|part|book|section)\b|\d+(?=[.:)\s]|$)|[IVXLCDM]+(?=[.:)]))"
)


def numbered_title(title: str) -> bool:
    """Return whether a chapter title starts with its own number.

    Such a title needs no generated index in front of it in the library.

    Examples
    --------
    >>> numbered_title("1. You Are Here")
    True
    >>> numbered_title("IV: Heaven and Hell")
    True
    >>> numbered_title("CHAPTER 1 UP TO THE STARTING LINE")
    True
    >>> numbered_title("I Am Here")
    False
    """
    return NUMBERED_TITLE.match(title.strip()) is not None


LEADING_NUMBER = re.compile(r"\d+(?:[.:)]|$)")


def spoken_title(title: str) -> str:
    """Return a chapter title as it is read aloud, with "Chapter" before a leading number.

    Breeze often clips or drops a number that opens an utterance, so "1. You Are Here"
    is read as "Chapter 1. You Are Here". Only a number followed by ``.``, ``:``, ``)``
    or nothing counts, so a title such as "1984 and Beyond" is read unchanged.

    Examples
    --------
    >>> spoken_title("1. You Are Here")
    'Chapter 1. You Are Here'
    >>> spoken_title("1984 and Beyond")
    '1984 and Beyond'
    """
    return f"Chapter {title}" if LEADING_NUMBER.match(title) else title


def chapter_label(chapter: dict[str, Any]) -> str:
    """Return a chapter's title with its part in front, for output titles and file names.

    Examples
    --------
    >>> chapter_label({"title": "Chapter I", "part": "Book One: 1805"})
    'Book One: 1805 - Chapter I'
    >>> chapter_label({"title": "Chapter I"})
    'Chapter I'
    """
    part = chapter.get("part", "")
    return f"{part} - {chapter['title']}" if part else chapter["title"]


def _longest_quiet_seconds(samples: np.ndarray) -> float:
    """Return the longest stretch of near-silence in 16-bit samples, in seconds."""
    frame = int(SAMPLE_RATE * FRAME_SECONDS)
    usable = len(samples) // frame * frame
    if not usable:
        return 0.0
    blocks = samples[:usable].astype(np.float32).reshape(-1, frame) / 32768.0
    level_db = 20 * np.log10(np.sqrt(np.square(blocks).mean(axis=1)) + 1e-9)
    longest = run = 0
    for quiet in level_db < QUIET_FRAME_DB:
        run = run + 1 if quiet else 0
        longest = max(longest, run)
    return longest * FRAME_SECONDS


def length_error(samples: np.ndarray, text: str) -> float:
    """Return how far a chunk's length is from the expected length, as an absolute log ratio.

    Parameters
    ----------
    samples : numpy.ndarray
        16-bit mono samples at 24 kHz.
    text : str
        The text that was spoken.

    Returns
    -------
    float
        0.0 for the expected length; 0.69 for half or double it.
    """
    seconds = max(len(samples) / SAMPLE_RATE, 0.05)
    return abs(math.log(seconds / max(len(text) * SECONDS_PER_CHAR, 0.05)))


def fill_silence(pcm: bytes, rng: np.random.Generator | None = None) -> bytes:
    """Return 16-bit PCM with every exact-zero sample replaced by quiet room tone.

    Some playback devices (wired headphone adapters in particular) power down on digital
    silence and fade back in when sound returns, which swallows the next word. Low noise at
    ``ROOM_TONE_DB`` keeps them on and is inaudible at listening levels. Samples that are not
    zero are unchanged, so the length and timing stay the same.

    Parameters
    ----------
    pcm : bytes
        Mono signed 16-bit little-endian samples.
    rng : numpy.random.Generator, optional
        Source of the noise; a fresh generator when omitted.

    Returns
    -------
    bytes
        The same samples with room tone in place of the zeros.
    """
    samples = np.frombuffer(pcm, dtype=np.int16)
    zero = samples == 0
    if not zero.any():
        return pcm

    # Draw low-passed noise at the room tone level, nudging rounded zeros off zero
    rng = rng or np.random.default_rng()
    count = int(zero.sum())
    noise = np.convolve(rng.standard_normal(count + 7), np.ones(8) / 8, mode="valid")
    noise *= 10 ** (ROOM_TONE_DB / 20) * 32768 * np.sqrt(8)
    tone = np.clip(np.round(noise), -32767, 32767).astype(np.int16)
    tone[tone == 0] = rng.choice(np.array([-1, 1], dtype=np.int16), int((tone == 0).sum()))

    filled = samples.copy()
    filled[zero] = tone
    return filled.tobytes()


def check_chunk(samples: np.ndarray, text: str, *, hit_cap: bool) -> str | None:
    """Return why a spoken chunk should be regenerated, or None when it passes.

    Breeze can stop early, repeat itself until its length cap, or fall silent. The
    checks are the length against the text, the loudness, and the longest silence.

    Parameters
    ----------
    samples : numpy.ndarray
        16-bit mono samples at 24 kHz.
    text : str
        The text that was spoken.
    hit_cap : bool
        Whether Breeze stopped at its per-request length cap.

    Returns
    -------
    str or None
        A short reason, or None.

    Examples
    --------
    >>> check_chunk(np.zeros(24000, dtype=np.int16), "Hello there.", hit_cap=False)
    'silent'
    """
    seconds = len(samples) / SAMPLE_RATE
    expected = len(text) * SECONDS_PER_CHAR
    if hit_cap:
        return "reached Breeze's length cap"
    if seconds < max(0.3, MIN_LENGTH_RATIO * expected):
        return f"too short ({seconds:.1f} s for {len(text)} characters)"
    if seconds > MAX_LENGTH_RATIO * expected + 3.0:
        return f"too long ({seconds:.1f} s for {len(text)} characters)"
    energy = float(np.square(samples.astype(np.float64) / 32768.0).mean())
    if energy <= 0 or 10 * math.log10(energy) < MIN_RMS_DB:
        return "silent"
    quiet = _longest_quiet_seconds(samples)
    if quiet > MAX_QUIET_SECONDS:
        return f"{quiet:.1f} s of silence"
    return None


def new_job(
    title: str,
    chapters: list[tuple[str, list[tuple[str, float]]]],
    voice: dict[str, Any] | None,
    settings: dict[str, Any],
    speak_titles: bool,
    parts: list[str] | None = None,
) -> dict[str, Any]:
    """Build a job record for chapters that are already split into chunks.

    Parameters
    ----------
    title : str
        Job title, used in each chapter's output title.
    chapters : list
        Each chapter's title and its chunks as ``(text, pause_after_seconds)``.
    voice : dict or None
        The saved voice every chunk is cloned from, or None.
    settings : dict
        ``instruction``, ``cfg_scale`` and ``seed``.
    speak_titles : bool
        Whether each chapter's chunks begin with its title.
    parts : list of str, optional
        The part each chapter belongs to, or an empty string; none by default.
    """
    now = time.time()
    chapter_parts = parts or [""] * len(chapters)
    return {
        "id": secrets.token_hex(16),
        "title": title,
        "created": now,
        "updated": now,
        "state": "ready",
        "error": "",
        "voice_id": voice["id"] if voice else "",
        "voice_label": voice["label"] if voice else "",
        **settings,
        "speak_titles": speak_titles,
        "chars_total": sum(len(text) for _, chunks in chapters for text, _ in chunks),
        "chars_done": 0,
        "chunks_total": sum(len(chunks) for _, chunks in chapters),
        "chunks_done": 0,
        "retries": 0,
        "speech_s": 0.0,
        "generation_s": 0.0,
        "chapters": [
            {
                "title": chapter_title,
                "part": part,
                "state": "pending",
                "chars": sum(len(text) for text, _ in chunks),
                "chunks_total": len(chunks),
                "chunks_done": 0,
                "speech_s": 0.0,
                "generation_s": 0.0,
                "output_id": "",
                "warnings": [],
                "retries": [],
            }
            for (chapter_title, chunks), part in zip(chapters, chapter_parts, strict=True)
        ],
    }


class JobStore:
    """Narration jobs on disk: a record, a plan of chunks, and the chunks spoken so far.

    Parameters
    ----------
    root : Path
        Library directory; jobs live under ``jobs/`` in it and are created if missing.
    """

    def __init__(self, root: Path):
        self.dir = root / "jobs"
        self.dir.mkdir(parents=True, exist_ok=True)

    def _folder(self, job_id: str) -> Path:
        """Return a job's folder; the id must have passed :meth:`job`."""
        return self.dir / job_id

    def job(self, job_id: str) -> dict[str, Any] | None:
        """Return a job record, or None for an unknown or malformed id."""
        if not ID_PATTERN.fullmatch(job_id):
            return None
        return read_json(self._folder(job_id) / "job.json")

    def jobs(self) -> list[dict[str, Any]]:
        """Return every job, newest first."""
        found = [read_json(path / "job.json") for path in self.dir.iterdir() if path.is_dir()]
        return sorted((job for job in found if job), key=lambda job: job["created"], reverse=True)

    def save(self, job: dict[str, Any]) -> None:
        """Write a job record and stamp its update time."""
        job["updated"] = time.time()
        write_json(self._folder(job["id"]) / "job.json", job)

    def create(self, job: dict[str, Any], plan: list[list[tuple[str, float]]]) -> None:
        """Store a new job with the chunks it will speak, chapter by chapter."""
        folder = self._folder(job["id"])
        (folder / "chunks").mkdir(parents=True)
        write_json(folder / "plan.json", {"chapters": plan})
        self.save(job)

    def plan(self, job_id: str) -> list[list[tuple[str, float]]]:
        """Return each chapter's chunks as ``(text, pause_after_seconds)``."""
        stored = read_json(self._folder(job_id) / "plan.json") or {}
        return [[(text, float(pause)) for text, pause in chapter] for chapter in stored["chapters"]]

    def chunk_path(self, job_id: str, chapter: int, index: int) -> Path:
        """Return where a chunk's 16-bit PCM is stored."""
        return self._folder(job_id) / "chunks" / f"{chapter:04d}-{index:05d}.pcm"

    def write_chunk(self, job_id: str, chapter: int, index: int, pcm: bytes) -> None:
        """Store a spoken chunk, whole or not at all."""
        path = self.chunk_path(job_id, chapter, index)
        partial = path.with_name(path.name + ".part")
        partial.write_bytes(pcm)
        partial.replace(path)

    def clear_chunks(self, job_id: str, chapter: int) -> None:
        """Delete a chapter's chunk files once its audio is saved."""
        for path in (self._folder(job_id) / "chunks").glob(f"{chapter:04d}-*"):
            path.unlink()

    def delete(self, job_id: str) -> bool:
        """Delete a job and its chunk files; return whether it existed."""
        if self.job(job_id) is None:
            return False
        shutil.rmtree(self._folder(job_id))
        return True

    def interrupt_running(self) -> int:
        """Mark jobs left running by a stopped supervisor as interrupted; return how many."""
        count = 0
        for job in self.jobs():
            if job["state"] == "running":
                job["state"] = "interrupted"
                for chapter in job["chapters"]:
                    if chapter["state"] == "running":
                        chapter["state"] = "pending"
                self.save(job)
                count += 1
        return count
