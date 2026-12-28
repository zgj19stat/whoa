"""Check a first answer for evidence gaps and distinct supporting passages."""
import re

EXTERNAL = r"\b(?:outside|external|background)\s+knowledge\b"
OMISSION = (
    r"\b(?:not (?:stated|given|provided|specified|established|supported) (?:in|by) "
    r"(?:the |these )?passages|(?:the |these )?passages (?:do not|don't|never) "
    r"(?:state|say|establish|identify|give|name|provide|show|specify|link|connect|mention))\b"
)
GAP_PHRASE = re.compile(f"(?:{EXTERNAL}|{OMISSION})")
SOURCE = r"(?:passages?|text|sources?|excerpts?|materials?|evidence|context|paragraphs?)"
VERB = (
    r"(?:stat(?:e|ed)|giv(?:e|en)|provid(?:e|ed)|specif(?:y|ied)|establish(?:ed)?|"
    r"support(?:ed)?|identif(?:y|ied)|nam(?:e|ed)|mention(?:ed)?|link(?:ed)?|connect(?:ed)?|"
    r"say|show(?:n)?|tell|indicat(?:e|ed)|confirm(?:ed)?|includ(?:e|ed)|cover(?:ed)?|contain(?:ed)?)"
)
GAP = re.compile("|".join((
    GAP_PHRASE.pattern,
    r"\b(?:general|world|prior|common|geographic(?:al)?) knowledge\b",
    rf"\b(?:no|none of the) {SOURCE}\b",
    rf"\b{SOURCE}\s+(?:(?:does|do|did) not|doesn't|don't|didn't|never)\s+"
    rf"(?:(?:explicitly|directly|actually)\s+)?{VERB}\b",
    rf"\b(?:not|nowhere)\s+(?:(?:explicitly|directly)\s+)?(?:{VERB}\s+)?"
    rf"(?:in|by|from)\s+(?:(?:the|these|given|provided|supplied|available)\s+)*{SOURCE}\b",
    rf"\bnot (?:the|in any) {SOURCE}\b",
    rf"\b(?:{SOURCE} (?:lack|lacks|omit|omits)|unstated|unsupported|unverified|"
    r"assum(?:e|es|ed|ing|ption)|presum(?:e|es|ed|ing|ption))\b",
)))

def first_screen(statement):
    chain = " ".join(statement["chain"].lower().replace("’", "'").split())
    gap = bool(GAP.search(chain))
    paragraphs = {q["matched_paragraph"] for q in statement["evidence"] if q.get("quote_valid")}
    return dict(gap=gap, distinct_paragraphs=len(paragraphs),
                send=gap or len(paragraphs) <= 1)
