"""Lossless references to words in the official task materials."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

# Standalone Han characters also occur in names quoted by the models.
WORDS = re.compile(r"[\u3400-\u9fff]|(?:(?![\u3400-\u9fff])\w)+", re.UNICODE)
TAG = "$musique_words"
CONTROL = re.compile(r"[A-Za-z0-9_.:/|+-]{1,164}\Z")
TEXT_FIELDS = {"question","text","quote","answer","reason","missing","chain","reference","aliases","default_answer",
               "left","right","previous","explanation","gold","accepted_reference_answers","matched_answer"}


class Vocabulary:
    def __init__(self, materials):
        words = set()
        for split in ("profiling","evaluation"):
            for kind in ("inputs","keys"):
                with (Path(materials)/f"{split}_{kind}.jsonl").open(encoding="utf-8") as stream:
                    for line in stream:
                        row=json.loads(line)
                        for s in [row.get("text",""), row.get("question",""), row.get("reference") or "", *row.get("aliases",[])]:
                            words.update(WORDS.findall(s))
        self.words = sorted(words)
        self.index = {w:i for i,w in enumerate(self.words)}
        self.digest = hashlib.sha256(json.dumps(self.words,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()

    @lru_cache(maxsize=32768)
    def encode_string(self, s):
        spans=[]
        start=0
        for token in WORDS.finditer(s):
            idx=self.index.get(token.group())
            if idx is None:
                continue
            if token.start()>start:
                spans.append(s[start:token.start()])
            spans.append(idx)
            start=token.end()
        if not spans:
            return s
        if start<len(s):
            spans.append(s[start:])
        return {TAG:spans}

    def encode(self,value,key=""):
        if isinstance(value,dict):
            return {k:self.encode(v,k) for k,v in value.items()}
        if isinstance(value,list):
            return [self.encode(v,key) for v in value]
        if isinstance(value,str) and (key in TEXT_FIELDS or not CONTROL.fullmatch(value)):
            return self.encode_string(value)
        return value

    def decode(self,value):
        if isinstance(value,dict):
            if TAG in value:
                return "".join(self.words[v] if isinstance(v,int) else v for v in value[TAG])
            return {k:self.decode(v) for k,v in value.items()}
        if isinstance(value,list):
            return [self.decode(v) for v in value]
        return value
