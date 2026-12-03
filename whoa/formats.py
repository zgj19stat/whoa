import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache


@lru_cache(maxsize=3200)
def material(text):
    passages, question = text.removeprefix('Passages:\n').rsplit('\n\nQuestion: ',1)
    chunks = re.split(r'(?m)^Paragraph (\d+): ', passages)
    assert not chunks[0].strip() and len(chunks)>2
    paragraphs = {int(n):v.strip() for n,v in zip(chunks[1::2],chunks[2::2])}
    return question.strip(), paragraphs


def tokens(text):
    normalized = unicodedata.normalize('NFKC',text).lower()
    return ''.join(c for c in normalized if not unicodedata.category(c).startswith('P')).split()


@lru_cache(maxsize=10000)
def passage_tokens(text):
    return tokens(text)


def window_match(quote, paragraph):
    words = tokens(quote)
    if not words or not paragraph:
        return False
    target = Counter(words)
    width = max(1, math.floor(1.5*len(words)))
    minimum = (4*len(words)+4)//5
    counts = Counter()
    hits = 0
    for pos, word in enumerate(paragraph):
        if pos>=width:
            old = paragraph[pos-width]
            if counts[old]<=target[old]:
                hits-=1
            counts[old]-=1
        counts[word]+=1
        if counts[word]<=target[word]:
            hits+=1
        if hits>=minimum:
            return True
    return False


def check_quote(entry, paragraphs):
    entry = entry if isinstance(entry,dict) else {'malformed':entry}
    quote = entry.get('quote')
    parts = [s.strip() for s in re.split(r'(?:\.{3,}|…+)',quote) if s.strip()] if isinstance(quote,str) else []
    first = entry.get('paragraph')
    ordered = ([first] if type(first) is int and first in paragraphs else [])+list(paragraphs)
    match = next((n for n in dict.fromkeys(ordered) if parts and
                  all(window_match(part,passage_tokens(paragraphs[n])) for part in parts)),None)
    return dict(entry,quote_valid=match is not None,matched_paragraph=match)


def nonempty(s):
    return isinstance(s,str) and bool(s.strip())

