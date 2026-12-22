import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sentences import SentenceSplitter  # noqa: E402


def run(chunks, lang="en"):
    s = SentenceSplitter(lang)
    out = []
    for c in chunks:
        out += s.feed(c)
    return out + s.finish()


def test_splits_sentences_across_chunks():
    assert run(["Hello the", "re. How are ", "you? Fine"]) == ["Hello there.", "How are you?", "Fine"]


def test_strips_markdown():
    assert run(["Done. See [docs](http://x.y) and `ls`.\n"]) == ["Done.", "See docs and ls."]
    assert run(["## **Title** here.\n"]) == ["Title here."]


def test_code_block_is_replaced_by_notice():
    out = run(["Here it is. ```py\nprint(1)\n``` Anything else?"])
    assert out == ["Here it is.", "I left the code on screen.", "Anything else?"]


def test_unclosed_code_block_is_dropped():
    assert run(["Ok. ```py\nprint(1)"]) == ["Ok."]


def test_portuguese_notice():
    assert "Deixei o código" in run(["```x```"], lang="pt")[0]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
