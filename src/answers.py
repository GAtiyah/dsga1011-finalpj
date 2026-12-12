"""Locate final-answer markers in generated text and normalize their numbers."""

import re
from fractions import Fraction


# Require complete comma groups before stripping thousands separators.
DECIMAL = r"[+\-−]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]*)?|\.[0-9]+)"
NUMBER = rf"(?:\\frac\{{[ \t]*{DECIMAL}[ \t]*\}}\{{[ \t]*{DECIMAL}[ \t]*\}}|{DECIMAL}(?:[ \t]*/[ \t]*{DECIMAL})?)"
HASH_LINE = re.compile(rf"^[ \t]*(?P<mark>####)[ \t]*(?P<num>{NUMBER})[ \t]*\r?$", re.M)
END_BOX = re.compile(rf"\\boxed\s*\{{\s*(?P<num>{NUMBER})\s*\}}(?:\s|\$|\\\)|\\\]|[.,;:!?])*\Z")


def normalize_number(text):
    cleaned = text.replace(",", "").replace("−", "-")
    if cleaned.startswith(r"\frac"):
        a, b = re.findall(r"\{([^{}]+)\}", cleaned)
    else:
        a, _, b = cleaned.partition("/")
        b = b or "1"
    return str(Fraction(a.strip()) / Fraction(b.strip()))


def parse_answer(text):
    markers = []
    for match in HASH_LINE.finditer(text):
        try:
            markers.append((match.start("mark"), normalize_number(match["num"])))
        except ZeroDivisionError:
            continue
    box = END_BOX.search(text)
    boxed_value = None
    if box:
        try:
            boxed_value = normalize_number(box["num"])
        except ZeroDivisionError:
            pass
    if markers:
        value = markers[-1][1]
        return {"boundary": markers[0][0], "answer": value, "source": "####",
                "conflict": boxed_value is not None and boxed_value != value}
    if boxed_value is not None:
        return {"boundary": box.start(), "answer": boxed_value, "source": "boxed", "conflict": False}
    return {"boundary": None, "answer": None, "source": None, "conflict": False}
