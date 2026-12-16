"""Opt-in public search. No provider credentials or raw log blocks go to search."""
import html
import json
import re
import threading
import time
from html.parser import HTMLParser
from urllib import parse, request

TIMEOUT = 5
UA = "Succy-Console/1.0 (ComfyUI log assistance)"


def query_for(question, logs):
    # Prefer the exception signature, never send a stack, path, URL or long opaque ID.
    hits = re.findall(r"(?im)\b\w*(?:Error|Exception):[^\n]{0,180}", logs)
    text = hits[-1] if hits else question[:240]
    text = re.sub(r"(?i)\b(?:token|secret|password|api[_-]?key|bearer)\s*[:= ]+\s*\S+|\S*[\\/@]\S*|\S{32,}", "", text)
    return "ComfyUI " + " ".join(re.findall(r"[\w.-]+", text)[:14])


def _get(url, timeout):
    req = request.Request(url, headers={"User-Agent": UA})
    with request.urlopen(req, timeout=timeout) as response:
        return response.read(512_000).decode("utf-8", "replace")


class _Results(HTMLParser):
    def __init__(self):
        super().__init__()
        self.items = []
        self.field = None

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        a = dict(attrs)
        cls = a.get("class", "").split()
        if "result__a" in cls:
            href = a.get("href", "")
            url = parse.parse_qs(parse.urlsplit(href).query).get("uddg", [href])[0]
            self.items.append({"url": url, "title": "", "snippet": ""})
            self.field = "title"
        elif "result__snippet" in cls and self.items:
            self.field = "snippet"

    def handle_data(self, data):
        if self.field:
            self.items[-1][self.field] += data

    def handle_endtag(self, tag):
        if tag == "a":
            self.field = None


def _clean(text, limit):
    plain = re.sub(r"<[^>]*>", " ", str(text or ""))
    return " ".join(html.unescape(plain).split())[:limit]


def _items(raw):
    seen, out = set(), []
    for row in raw:
        url = row.get("html_url") or row.get("url") or ""
        if url in seen or len(url) > 320 or not re.fullmatch(r"https?://[^\s<>]+", url):
            continue
        title = _clean(row.get("title"), 120)
        if title:
            seen.add(url)
            out.append(dict(title=title, url=url, snippet=_clean(row.get("body") or row.get("snippet"), 490 - len(url))))
        if len(out) == 4:
            break
    return out


def _lookup(question, logs, query):
    deadline = time.monotonic() + TIMEOUT
    q = (query or query_for(question, logs)).strip()[:180]
    for github in (True, False):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            if github:
                url = "https://api.github.com/search/issues?" + parse.urlencode({"q": q + " is:issue", "per_page": 5})
                raw = json.loads(_get(url, remaining)).get("items", [])
            else:
                parser = _Results()
                parser.feed(_get("https://html.duckduckgo.com/html/?" + parse.urlencode({"q": q}), remaining))
                raw = parser.items
            items = _items(raw)
            if items:
                return {"ok": True, "items": items}
        except Exception:
            continue
    return {"ok": False, "note": "Web search unavailable", "items": []}


def search(question, logs="", query=""):
    # urllib's socket timeout alone cannot bound DNS or a response trickling in.
    result = []

    def run():
        try:
            result.append(_lookup(question, logs, query))
        except Exception:
            pass

    worker = threading.Thread(target=run, daemon=True, name="Succy Console search")
    worker.start()
    worker.join(TIMEOUT)
    return result[0] if result else {"ok": False, "note": "Web search unavailable", "items": []}
