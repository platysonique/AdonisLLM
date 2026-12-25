"""The starter tool: read a web page."""
from html.parser import HTMLParser

import httpx

TAGS = ["web"]
_SKIP = {"script", "style", "noscript", "svg", "head", "template"}
_BREAK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "pre"}


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.out, self.off, self.title, self.in_title = [], 0, "", False

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP:
            self.off += 1
        if tag == "title":
            self.in_title = True
        if tag in _BREAK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIP and self.off:
            self.off -= 1
        if tag == "title":
            self.in_title = False

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        elif not self.off:
            self.out.append(data)


def read_page(url: str, max_chars: int = 12000) -> dict:
    """Fetch a web address and return the page as clean text, without its code and styling.

    url: the address, starting with http:// or https://
    max_chars: how much of the text to return at most
    """
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    r = httpx.get(url, follow_redirects=True, timeout=30,
                  headers={"User-Agent": "Mozilla/5.0 (compatible; AdonisLLM read_page)"})
    kind = r.headers.get("content-type", "")
    if "html" not in kind:
        text, title = r.text, ""
    else:
        t = _Text()
        t.feed(r.text)
        title = " ".join(t.title.split())
        lines = [" ".join(ln.split()) for ln in "".join(t.out).splitlines()]
        text = "\n".join(ln for ln in lines if ln)
    return {"url": str(r.url), "status": r.status_code, "title": title, "characters": len(text),
            "text": text[:max(200, int(max_chars))], "cut": len(text) > max_chars}
