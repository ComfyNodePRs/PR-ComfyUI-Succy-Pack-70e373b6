"""D-762. Keep parsing and HTTP readers off the threads writing ComfyUI's console."""
import logging
import re
import sys
import threading
import time
from collections import deque
from pathlib import Path

CAP = 1_500_000
LINE = 16384
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
ERROR = re.compile(r"\b(?:traceback|error|exception|critical|fatal|invalid prompt|failed to validate prompt)\b|\b\w+(?:Error|Exception):", re.I)
WARN = re.compile(r"\b(?:warn(?:ing)?|[a-z]+warning)\b", re.I)
START = re.compile(r"\bgot prompt\b", re.I)
END = re.compile(r"Prompt executed in\s+([\d.:]+)", re.I)
BOOT = re.compile(r"(?im)^.*?(?:\*\* ComfyUI startup time:|\[START\] Security scan)")


def _seconds(raw):
    result = 0.
    for part in raw.split(":"):
        result = result * 60 + float(part)
    return result


def _errors(rows):
    """Keep traceback bodies together. Context never crosses a run boundary."""
    spans = []
    for i, (_, _, text, level, section) in enumerate(rows):
        if not level:
            continue
        lo, hi = i, i + 1
        for _ in range(2):
            if lo and rows[lo - 1][4] == section:
                lo -= 1
        if "traceback" in text.lower():
            while hi < len(rows) and rows[hi][4] == section:
                body = rows[hi][2]
                hi += 1
                if body and not body[0].isspace():
                    break
        for _ in range(2):
            if hi < len(rows) and rows[hi][4] == section:
                hi += 1
        if spans and lo < spans[-1][1]:
            spans[-1] = (spans[-1][0], max(hi, spans[-1][1]))
        else:
            spans.append((lo, hi))
    def excerpt(a, b):
        lines = []
        for _, _, text, level, _ in rows[a:b]:
            if level and lines and lines[-1] == text:
                continue
            lines.append(text)
        return "\n".join(lines)
    return "\n\n".join(dict.fromkeys(excerpt(a, b) for a, b in spans))


class Capture:
    def __init__(self, limit=4000, cap=CAP):
        self.limit, self.cap = limit, cap
        self.lock = threading.Lock()
        self.rows = deque()
        self.size = self.seq = self.errors = self.warnings = 0
        self.section = "startup"
        self.run = self.started = self.duration = None
        self.partial = {}
        self.live, self.live_channel = "", None
        self.blocks = self.stats = None

    def bootstrap(self, path):
        try:
            with Path(path).open("rb") as f:
                f.seek(max(0, f.seek(0, 2) - self.cap))
                text = f.read().decode("utf-8-sig", "replace")
        except OSError:
            return
        starts = list(BOOT.finditer(text))
        if starts:
            start = starts[-1].start()
            # Manager's security scan normally precedes the timestamp.
            if len(starts) > 1 and "Security scan" in starts[-2][0] and "startup time" in starts[-1][0]:
                start = starts[-2].start()
            text = text[start:]
        if text:
            self.feed(text.rstrip("\r\n") + "\n")

    def feed(self, text, channel="stdout"):
        with self.lock:
            line, overwrite = self.partial.get(channel, ("", False))
            for piece in re.findall(r"[^\r\n]+|\r|\n", ANSI.sub("", text)):
                if piece == "\r":
                    overwrite = True
                elif piece == "\n":
                    if line:
                        self._commit(line.rstrip())
                    line, overwrite = "", False
                else:
                    line = (("" if overwrite else line) + piece)[-LINE:]
                    overwrite = False
                    if line.strip():
                        self.live, self.live_channel = line.rstrip(), channel
            self.partial[channel] = (line, overwrite)

    def _commit(self, line):
        if not line:
            return
        data = line.encode("utf-8", "replace")[-max(1, self.cap - 1):]
        line = data.decode("utf-8", "ignore")
        self.seq += 1
        if START.search(line):
            self.section = self.run = self.seq
            self.started, self.duration = time.monotonic(), None
            self.errors = self.warnings = 0
        level = "error" if ERROR.search(line) else "warn" if WARN.search(line) else ""
        if self.section != "between" or self.run is None:
            self.errors += level == "error"
            self.warnings += level == "warn"
        self.rows.append((self.seq, len(data) + 1, line, level, self.section))
        self.size += len(data) + 1
        while len(self.rows) > self.limit or self.size > self.cap:
            self.size -= self.rows.popleft()[1]
        self.blocks = None
        if self.section == "startup" and "To see the GUI go to:" in line:
            self.section = "between"
        if self.started is not None:
            end = END.search(line)
            if end or "failed to validate prompt" in line.lower() or "invalid prompt:" in line.lower():
                self.duration = time.monotonic() - self.started
                if end:
                    try:
                        self.duration = _seconds(end[1])
                    except ValueError:
                        pass
                else:
                    self.errors = max(1, self.errors)
                self.started, self.section = None, "between"

    def _index(self):
        if self.blocks is None:
            rows = list(self.rows)
            self.blocks = {
                "startup": "\n".join(r[2] for r in rows if r[4] == "startup"),
                "last_run": "\n".join(r[2] for r in rows if r[4] == self.run),
                "errors": _errors(rows),
            }
            self.stats = {k: {"chars": len(v), "tokens": (len(v) + 3) // 4} for k, v in self.blocks.items()}

    def selected(self, kinds):
        """One generation of the ring for the whole question, even across a new prompt."""
        with self.lock:
            self._index()
            return {k: self.blocks[k] for k in kinds}

    def block(self, kind):
        with self.lock:
            if kind == "all":
                return "\n".join(r[2] for r in self.rows)
            self._index()
            return self.blocks[kind]

    def snapshot(self, since=0):
        with self.lock:
            self._index()
            reset = since > self.seq or bool(self.rows and since < self.rows[0][0] - 1)
            rows = []
            for seq, _, text, level, _ in reversed(self.rows):
                if not reset and seq <= since:
                    break
                rows.append({"seq": seq, "text": text, "level": level})
            running = self.started is not None
            return dict(seq=self.seq, first=self.rows[0][0] if self.rows else 0,
                        reset=reset, lines=rows[::-1], live_line=self.live,
                        partial=bool(self.partial.get(self.live_channel, ("", False))[0]),
                        running=running, status="error" if self.errors else "running" if running else "idle",
                        last_duration=round(time.monotonic() - self.started, 2) if running else self.duration,
                        error_count=self.errors, warn_count=self.warnings, blocks=self.stats)


class Tee:
    """Preserve the stream's interface and write result. Capture is always best effort."""
    def __init__(self, stream, channel, submit):
        self.stream, self.channel, self.submit = stream, channel, submit

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def write(self, text):
        result = self.stream.write(text)
        try:
            if text:
                self.submit((text[-CAP:], self.channel))
        except Exception:
            pass
        return result

    def writelines(self, lines):
        for line in lines:
            self.write(line)


class _Listener(logging.Handler):
    """ComfyUI's own words (got prompt, errors) go to the stream it bound at start, which another pack may have wrapped since:
    they are heard at the logger, never through sys.stdout / stderr. A lady listens at the door, not at the chimney."""
    def __init__(self, submit, level):
        super().__init__(level)
        self.submit = submit

    def emit(self, record):
        try:
            tag = f"[{record.levelname}] " if record.levelno >= logging.WARNING else ""
            self.submit(((tag + self.format(record))[-CAP:] + "\n", "log"))
        except Exception:
            pass


class _Inbox:
    """Keep the freshest output even in a burst. Producers never wait for the parser."""
    def __init__(self):
        self.ready = threading.Condition()
        self.items = deque()
        self.chars = 0

    def submit(self, pair):
        with self.ready:
            self.items.append(pair)
            self.chars += len(pair[0])
            while len(self.items) > 8192 or self.chars > CAP:
                self.chars -= len(self.items.popleft()[0])
            self.ready.notify()

    def drain(self, capture):
        while True:
            with self.ready:
                while not self.items:
                    self.ready.wait()
                pair = self.items.popleft()
                self.chars -= len(pair[0])
            try:
                capture.feed(*pair)
            except Exception:
                pass


def install(path):
    if isinstance(sys.stdout, Tee):
        return sys.stdout.capture
    capture = Capture()
    capture.bootstrap(path)
    pending = _Inbox()
    threading.Thread(target=pending.drain, args=(capture,), daemon=True, name="Succy Console").start()
    for channel in ("stdout", "stderr"):
        original = getattr(sys, channel)
        if original is None:
            continue
        tee = Tee(original, channel, pending.submit)
        tee.capture = capture
        setattr(sys, channel, tee)
    root = logging.getLogger()
    # as loud as the console itself: the root logger also lets through what only the detail file wants
    shown = [h.level for h in root.handlers if isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)]
    root.addHandler(_Listener(pending.submit, min(shown, default=logging.INFO)))
    return capture
