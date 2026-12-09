"""Supplementary material is printed as appendices of the manuscript. This module maps the former
Supplementary Section numbers S1-S23 to appendix labels (LaTeX) or appendix letters (plain text, used in
the response letters), and rewrites references in either form.

Printed appendices: data files and checksums, Semantic Bridge mapping, algorithms. Every other former
supplementary section is replaced by a reference to its result files in the code repository. Sections that repeated a table of the main text (S0, S3, S4, S5, S6, S9,
S19, S20, S22) or reported secondary checks (S7, S8, S17) are not printed; their result files are in the
code repository.
"""
import re

ORDER = [1, 2, 23]
LETTER = {s: chr(ord("A") + i) for i, s in enumerate(ORDER)}
ALG = {1: "alg:fwc", 2: "alg:cder", 3: "alg:cer"}


def _expand(lst):
    out = []
    for a, b in re.findall(r"S(\d+)(?:--S(\d+))?", lst):
        a = int(a)
        out += list(range(a, int(b) + 1)) if b else [a]
    return [x for x in out if x in LETTER]


def _join(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def convert(text, latex=True):
    ref = (lambda n: f"\\ref{{app:s{n}}}") if latex else (lambda n: LETTER[n])
    text = text.replace("Supplementary Fig.~S1", "Fig.~\\ref{fig:s_detection}" if latex else "Fig. E1")
    text = text.replace("Supplementary Fig. S1", "Fig.~\\ref{fig:s_detection}" if latex else "the appendix figure of Appendix E")
    text = text.replace("Fig. S1", "the appendix figure of Appendix E") if not latex else text
    text = re.sub(r"Supplementary Algorithms S1--S3(, Section S23)?",
                  ("Algorithms~\\ref{alg:fwc}--\\ref{alg:cer} (Appendix~\\ref{app:s23})" if latex else f"Algorithms 1-3 (Appendix {LETTER[23]})"), text)
    text = re.sub(r"Supplementary Algorithm S(\d)", lambda m: (f"Algorithm~\\ref{{{ALG[int(m.group(1))]}}}" if latex
                                                                else f"Algorithm {m.group(1)} (Appendix {LETTER[23]})"), text)

    def many(m):
        items = _expand(m.group(1))
        tail = m.group(0)[len(m.group(0).rstrip()):]
        if not items:
            return "the result files in the code repository" + tail
        word = "Appendix" if len(items) == 1 else "Appendices"
        sep = "~" if latex else " "
        tail = m.group(0)[len(m.group(0).rstrip()):]
        return word + sep + _join([ref(n) for n in items]) + tail
    text = re.sub(r"Supplementary Sections? ((?:S\d+(?:--S\d+)?(?:, | and |,| )?)+)", many, text)
    text = re.sub(r"Supplementary Section S0\b", "Table 3", text)
    text = re.sub(r"Supplementary Section S9\b", "Table 1", text)
    text = text.replace("Supplementary Information", "the appendices").replace("Supplementary information", "the appendices")
    if not latex:
        text = re.sub(r"\bSupplementary B2, S6\b", f"Appendices {LETTER[11]} and {LETTER[6]}", text)
        text = re.sub(r"\bSupplementary \(imbalance ablation\)", f"Appendix {LETTER[13]}", text)
    return text
