"""Grading of ProloNg answers by code (Appendix C.1).

An answer claims that the program proves the query and gives one path of the proof. The path is correct if it starts
at the query, each step uses a line of the program that matches its goal, each next goal is a condition of the rule
just used, and the last line is a fact.
"""
from functools import lru_cache
import re

LITERAL = re.compile(r"([a-z]\w*)\s*\(([^()]*)\)")


def norm(text):
    return re.sub(r"\s+", "", text or "").rstrip(".")


def literals(text):
    """All literals of a string as (predicate, arguments)."""
    return [(name, tuple(x.strip() for x in args.split(","))) for name, args in LITERAL.findall(text or "")]


class Program:
    def __init__(self, text, query):
        self.lines = {norm(line): line for line in text.splitlines() if line.strip()}
        self.rules, self.facts = {}, {}
        for line in self.lines.values():
            head, *body = literals(line)
            if ":-" in line:
                self.rules[head[0]] = head[1], body
            else:
                self.facts.setdefault(head[0], set()).add(head[1])
        self.query = literals(query)[0]
        self.needed = self._leaves()
        self.absent = [goal for goal in self.needed if goal[1] not in self.facts.get(goal[0], ())]
        self.provable = not self.absent

    def body(self, goal):
        """Conditions of the rule for this goal, with its constants filled in."""
        head, conditions = self.rules[goal[0]]
        bound = dict(zip(head, goal[1]))
        return [(name, tuple(bound[x] for x in args)) for name, args in conditions]

    def _leaves(self):
        todo, out = [self.query], []
        while todo:
            goal = todo.pop()
            if goal[0] in self.rules:
                todo += self.body(goal)
            else:
                out.append(goal)
        return out

    def path_holds(self, path, to_fact):
        """Whether every step holds. An answer must also end in a fact, whereas the path of a claim need not."""
        if not path:
            return False
        want = [self.query]
        for i, step in enumerate(path):
            goal = (literals(step["goal"]) or [None])[0]
            if goal not in want or norm(step["line"]) not in self.lines:
                return False
            used = literals(step["line"])[0]
            if goal[0] not in self.rules:
                return to_fact and used == goal and i == len(path) - 1
            if used[0] != goal[0]:
                return False
            want = self.body(goal)
        return not to_fact

    def claim_status(self, missing, path):
        """True status of the claim that the fact `missing` is absent, given the path to the rule that needs it."""
        name, args = literals(missing)[0]
        if args in self.facts.get(name, ()):
            return "STATED"
        if name in self.rules:
            return "RULE"
        if self.path_holds(path, False) and (name, args) in self.body(literals(path[-1]["goal"])[0]):
            return "NOT_STATED"
        return "NOT_NEEDED"


@lru_cache(64)
def _lines(program):
    return frozenset(norm(line) for line in program.splitlines() if line.strip())


def path_features(path, program):
    """The path features of an answer: share of steps whose line is in the program, number of steps (in units of 20),
    whether each line leads to the next goal, and whether the last line is a fact."""
    found = [norm(step["line"]) in _lines(program) for step in path]
    linked = all(literals(b["goal"]) and literals(b["goal"])[0][0] + "(" in norm(a["line"])
                 for a, b in zip(path, path[1:]))
    ends_in_fact = bool(path) and found[-1] and ":-" not in path[-1]["line"]
    return [sum(found) / max(1, len(path)), len(path) / 20, float(linked and len(path) > 0), float(ends_in_fact)]
