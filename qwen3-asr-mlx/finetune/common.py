"""Shared helpers for the GOSIM → Qwen3-ASR fine-tuning pipeline.

Pure Python + numpy/soundfile so the text parts can be unit-tested on a laptop;
GPU-only code lives in the numbered scripts.
"""
import json
import re
import unicodedata
from pathlib import Path

import numpy as np

SR = 16000
SENT_END = "。！？!?；;"
_PUNCT_EXTRA = set("“”‘’《》〈〉【】…—～·`^|\\_+=*&%$#@<>/")
_CJK = re.compile(r"[一-鿿]")
# A block of 1-30 chars repeated 6+ times back-to-back: the signature of a decoding loop.
# (4 repeats was too eager: real stutters like "一个一个一个一个" are verbatim speech.)
LOOP_RE = re.compile(r"(.{1,30}?)\1{5,}", re.DOTALL)
_TIME_RE = re.compile(r"(?:(\d{1,2}):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")


# ---------------------------------------------------------------- text ----
def norm_zh(s: str):
    """Normalize for CER: NFKC fold, lowercase Latin, drop whitespace + punctuation.

    Returns (normalized_text, index_map) where index_map[i] is the position in the
    original string of normalized char i (needed to map alignments back).
    """
    out, idx = [], []
    for i, ch in enumerate(s):
        for c in unicodedata.normalize("NFKC", ch).lower():
            if c.isspace() or c in _PUNCT_EXTRA or unicodedata.category(c).startswith("P"):
                continue
            out.append(c)
            idx.append(i)
    return "".join(out), idx


def _levenshtein(a: str, b: str) -> int:
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(a, b)
    except ImportError:
        pass
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str):
    """Character error rate on normalized text. None if the reference is empty."""
    r, _ = norm_zh(ref)
    h, _ = norm_zh(hyp)
    if not r:
        return None
    return _levenshtein(r, h) / len(r)


_LATIN_TOK = re.compile(r"[a-z0-9][a-z0-9+.#_-]*")


def mixed_tokens(s: str):
    """Units for mixed Chinese/English scoring: each CJK char is a token, each Latin word is a token."""
    n, _ = norm_zh(s)
    toks, buf = [], ""
    for c in n:
        if "一" <= c <= "鿿":
            if buf:
                toks.append(buf)
                buf = ""
            toks.append(c)
        else:
            buf += c
    if buf:
        toks.append(buf)
    out = []
    for t in toks:
        out += _LATIN_TOK.findall(t) if not ("一" <= t[0] <= "鿿") else [t]
    return out


def mer(ref: str, hyp: str):
    """Mixed error rate (ASCEND/SEAME convention): edit distance over CJK-char + English-word tokens."""
    r, h = mixed_tokens(ref), mixed_tokens(hyp)
    if not r:
        return None
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(r, h) / len(r)
    except ImportError:
        prev = list(range(len(h) + 1))
        for i, x in enumerate(r, 1):
            cur = [i]
            for j, y in enumerate(h, 1):
                cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
            prev = cur
        return prev[-1] / len(r)


def has_loop(text: str) -> bool:
    return bool(LOOP_RE.search(text))


def collapse_repeats(text: str, max_n: int = 12, min_rep: int = 3) -> str:
    """Collapse a unit of 1..max_n chars repeated >= min_rep times in a row into one copy (a degenerate decoding
    loop, e.g. 牙龈肿痛，牙龈肿痛，牙龈肿痛…). Scoring with this mirrors a runtime loop guard; it does not touch
    genuine double words."""
    for n in range(max_n, 0, -1):
        text = re.sub(r"((?:.{%d}?)(?:[，,。、\s]*))\1{%d,}" % (n, min_rep - 1), r"\1", text)
    return text


def is_cjk_heavy(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(1 for c in letters if _CJK.match(c)) / len(letters) > 0.5


def join_cues(parts):
    """Join subtitle cues: no separator between CJK, a space between Latin words."""
    out = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if out and out[-1].isascii() and out[-1].isalnum() and p[0].isascii() and p[0].isalnum():
            out += " "
        out += p
    return out


def latin_terms(text: str, min_len: int = 3):
    """English/tech terms in a Chinese transcript — cheap 'context' candidates."""
    seen, terms = set(), []
    for t in re.findall(r"[A-Za-z][A-Za-z0-9+.#_-]{%d,}" % (min_len - 1), text):
        k = t.lower()
        if k not in seen:
            seen.add(k)
            terms.append(t)
    return terms


# ----------------------------------------------------------- subtitles ----
def _sec(m):
    h, mi, s, ms = m
    return (int(h) if h else 0) * 3600 + int(mi) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def parse_srt_vtt(path):
    """Return [(start_sec, end_sec, text)] from an .srt or .vtt file."""
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    cues = []
    for block in re.split(r"\n\s*\n", text):
        lines = [l for l in block.strip().splitlines() if l.strip()]
        tl = [i for i, l in enumerate(lines) if "-->" in l]
        if not tl:
            continue
        ts = _TIME_RE.findall(lines[tl[0]])
        if len(ts) < 2:
            continue
        body = re.sub(r"<[^>]+>", "", " ".join(lines[tl[0] + 1:])).strip()
        if body:
            cues.append((_sec(ts[0]), _sec(ts[1]), body))
    return cues


def merge_cues(cues, min_sec=6.0, max_sec=28.0, max_gap=1.0):
    """Merge consecutive cues into training-sized segments.

    A segment closes when adding the next cue would exceed max_sec, when the gap
    between cues exceeds max_gap, or when it is already >= min_sec and ends a sentence.
    Returns [(start, end, text)].
    """
    segs, cur = [], None
    for s, e, t in cues:
        if cur is None:
            cur = [s, e, [t]]
            continue
        ends_sentence = cur[2][-1].rstrip()[-1:] in SENT_END
        fits = (e - cur[0]) <= max_sec and (s - cur[1]) <= max_gap
        if fits and not (ends_sentence and (cur[1] - cur[0]) >= min_sec):
            cur[1] = e
            cur[2].append(t)
        else:
            segs.append((cur[0], cur[1], join_cues(cur[2])))
            cur = [s, e, [t]]
    if cur:
        segs.append((cur[0], cur[1], join_cues(cur[2])))
    return segs


def read_transcript(path):
    """Return ('cues', [(s,e,text)]) for srt/vtt, or ('text', full_text) for txt/md."""
    p = Path(path)
    if p.suffix.lower() in (".srt", ".vtt"):
        return "cues", parse_srt_vtt(p)
    return "text", p.read_text(encoding="utf-8-sig", errors="replace")


# --------------------------------------------------------------- audio ----
def load_wav(path):
    import soundfile as sf
    a, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != SR:
        import librosa
        a = librosa.resample(a, orig_sr=sr, target_sr=SR)
    return a.astype(np.float32)


def write_wav(path, a):
    import soundfile as sf
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), a, SR, subtype="PCM_16")


def chunk_audio(a, chunk_sec=30.0):
    n = int(chunk_sec * SR)
    return [(i / SR, a[i:i + n]) for i in range(0, len(a), n) if len(a[i:i + n]) >= SR // 2]


# ---------------------------------------------------------------- misc ----
def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def talk_info(audio_path):
    """(title, description) from yt-dlp's sidecar .info.json if present."""
    p = Path(audio_path).with_suffix(".info.json")
    if p.exists():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            return d.get("title", "") or "", d.get("description", "") or ""
        except Exception:
            pass
    return "", ""


def talk_title(audio_path):
    return talk_info(audio_path)[0]


def new_cjk_chars(merged, *sources):
    """CJK characters in `merged` that appear in none of the sources — a hallucination signal.
    Legit homophone fixes also add a few (币→臂), so treat as a soft score, not a hard reject."""
    seen = set("".join(sources))
    return sum(1 for c in merged if _CJK.match(c) and c not in seen)
