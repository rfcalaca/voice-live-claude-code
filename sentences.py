"""Turns streamed text deltas into speakable sentences (no heavy dependencies)."""
import re

CODE_NOTICE = {
    "pt": "Deixei o código na tela.",
    "en": "I left the code on screen.",
}


class SentenceSplitter:
    """Receives text deltas and returns complete sentences; skips code blocks."""

    def __init__(self, lang="pt"):
        self.buf = ""
        self.in_code = False
        self.code_notice = CODE_NOTICE.get(lang, CODE_NOTICE["en"])

    @staticmethod
    def _clean(s):
        s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)  # [text](url) -> text
        s = re.sub(r"`([^`]*)`", r"\1", s)  # inline code
        s = re.sub(r"(?m)^\s{0,3}(#{1,6}|[-*>])\s*", "", s)  # headings, bullets, quotes
        s = re.sub(r"[*_~#]", "", s)
        return re.sub(r"\s+", " ", s).strip()

    def feed(self, delta):
        self.buf += delta
        out = []
        while "```" in self.buf:
            before, _, rest = self.buf.partition("```")
            if not self.in_code and before.strip():
                out += self._flush(before)
            self.in_code = not self.in_code
            if not self.in_code:
                out.append(self.code_notice)
            self.buf = rest
        if self.in_code:
            return out
        return out + self._cut()

    def _cut(self):
        sentences = []
        while True:
            m = re.search(r"(?<=[.!?…])\s+|\n+", self.buf)
            if not m:
                break
            sentence, self.buf = self.buf[: m.start()], self.buf[m.end():]
            sentence = self._clean(sentence)
            if len(sentence) >= 3:
                sentences.append(sentence)
        return sentences

    def _flush(self, text):
        self.buf = text
        out = self._cut()
        rest = self._clean(self.buf)
        if rest:
            out.append(rest)
        self.buf = ""
        return out

    def finish(self):
        if self.in_code:
            self.in_code = False
            self.buf = ""
            return []
        rest = self._clean(self.buf)
        self.buf = ""
        return [rest] if len(rest) >= 2 else []
