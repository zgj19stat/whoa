from collections import Counter,defaultdict
from dataclasses import dataclass
from pathlib import Path
import json,re,unicodedata
from hashlib import sha256
MODELS=("gpt-6.2-astra","gpt-6.1-sol","claude-opus-5-5")
STEP_VERDICTS=("SUPPORTED","NOT_SUPPORTED","UNCLEAR")
FINAL_A=("VALID","OTHER_ANSWER","AMBIGUOUS","NO_SUPPORTED_ANSWER","UNCLEAR")
FINAL_U=("GOLD_ANSWER","OTHER_ANSWER","NOT_ANSWERABLE","UNCLEAR")
REVIEWERS=("gpt-6.1-terra","claude-sonnet-5-5")


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


@dataclass(frozen=True)
class Pair:
    pair: str
    a: dict
    u: dict

    @classmethod
    def load(cls, path, pair, offsets):
        records = []
        with path.open('rb') as handle:
            for side in ('A', 'U'):
                handle.seek(offsets[side])
                row = json.loads(handle.readline())
                assert row['id'] == pair and row['answerable'] is (side == 'A')
                records.append(row)
        return cls(pair, *records)

    @property
    def missing(self):
        return [i for i, s in enumerate(self.u['question_decomposition'], 1) if s['paragraph_support_idx'] is None]

    def expand(self, index):
        steps = self.a['question_decomposition']
        step = steps[index - 1]

        def substitute(match):
            cited = int(match[1])
            assert 1 <= cited < index
            return steps[cited - 1]['answer']

        return re.sub(r'#(\d+)\b', substitute, step['question']), step['answer']

    def passages(self, kind):
        row = self.a if kind == 'A' else self.u
        return {p['idx']: (p['title'], p['paragraph_text']) for p in row['paragraphs']}

    def variables(self, kind, step=None):
        if kind == 'C':
            return {'resolved_question': self.expand(step)[0]}
        passages = self.passages(kind)
        descriptions = []
        gold_chain = self.a['question_decomposition']
        for index in (range(1, len(gold_chain) + 1) if kind == 'A' else self.missing):
            question, answer = self.expand(index)
            lines = [f'Step {index}: {question}', f'  Gold sub-answer: {answer}']
            if kind == 'A':
                passage = gold_chain[index - 1]['paragraph_support_idx']
                title, text = passages[passage]
                lines.append(f'  Supporting passage [{passage}] {title}: {text}')
            descriptions.append('\n'.join(lines))
        return {'question': self.a['question'], 'answer': self.a['answer'],
                'aliases': ' | '.join(self.a['answer_aliases']), 'steps': '\n'.join(descriptions),
                'passages': '\n'.join(f'[{i}] {t}: {p}' for i, (t, p) in passages.items())}


def render(folder, kind, variables):
    source = (folder / f'{kind}.txt').read_text()
    system, user = source.removeprefix('SYSTEM\n').split('\nUSER\n', 1)
    return system.strip(), re.sub(r'\{([A-Za-z_]+)\}', lambda m: variables[m[1]], user).strip()


def words(text):
    return norm(''.join(ch for ch in unicodedata.normalize('NFKC', text) if not unicodedata.category(ch).startswith('P')))


def quote_in(quote, text):
    if not isinstance(quote, str):
        return False
    normalized = words(quote)
    return bool(normalized) and normalized in words(text)


def outcome(pair, kind, visible):
    if kind == 'equivalence':
        verdict = visible.strip()
        if verdict not in ('SAME', 'DIFFERENT'):
            raise ValueError('equivalence_format')
        return verdict
    result = json.loads(visible)
    if not isinstance(result, dict):
        raise ValueError('expected_json_object')
    if kind == 'C':
        answer = result.get('answer')
        if not isinstance(answer, str) or not answer.strip() or result.get('confidence') not in ('high', 'medium', 'low'):
            raise ValueError('memory_format')
        return result

    steps_key = 'steps' if kind == 'A' else 'removed_steps'
    final_key = 'final_answer' if kind == 'A' else 'whole_question'
    steps, final = result[steps_key], result[final_key]
    passages = pair.passages(kind)
    chain = pair.a['question_decomposition']
    expected = list(range(1, len(chain) + 1)) if kind == 'A' else pair.missing
    if (not isinstance(steps, list) or len(steps) != len(expected)
            or sorted(item['step'] for item in steps) != expected):
        raise ValueError('step_set')
    if final['verdict'] not in (FINAL_A if kind == 'A' else FINAL_U):
        raise ValueError('final_verdict')
    for item in steps:
        verdict = item['verdict']
        if verdict not in STEP_VERDICTS:
            raise ValueError('step_verdict')
        if verdict == 'SUPPORTED':
            idx = chain[item['step'] - 1]['paragraph_support_idx'] if kind == 'A' else item.get('passage')
            if idx not in passages or not quote_in(item.get('quote'), '\n'.join(passages[idx])):
                raise ValueError('step_quote')
    if kind == 'U' and final['verdict'] in ('GOLD_ANSWER', 'OTHER_ANSWER'):
        if not isinstance(final.get('answer'), str) or not final['answer'].strip() or not final.get('evidence'):
            raise ValueError('missing_whole_evidence')
        for evidence in final['evidence']:
            idx = evidence['passage']
            source = pair.a['question'] if idx == 'question' else '\n'.join(passages[idx])
            if not quote_in(evidence.get('quote'), source):
                raise ValueError('whole_quote')
    return result


def memory_score(answer, reference):
    if norm(answer).removesuffix('.') == 'unknown':
        return False
    if norm(answer) == norm(reference):
        return True
    return None


def reduce_votes(pair, data, memory, models=MODELS, threshold=2, use_c=True, use_final=True):
    def tally(answers, positive, negative):
        if sum(x in positive for x in answers) >= threshold:
            return True
        if sum(x in negative for x in answers) >= threshold:
            return False
        return None

    def field(model, kind, field_name, step=None):
        outcome = data.get((model, kind))
        if outcome is None:
            return None
        field = outcome[field_name]
        return field['verdict'] if step is None else next(r['verdict'] for r in field if r['step'] == step)

    a_steps = [tally([field(m, 'A', 'steps', i) for m in models], {'NOT_SUPPORTED'}, {'SUPPORTED'})
               for i in range(1, len(pair.a['question_decomposition']) + 1)]
    a_end = tally([field(m, 'A', 'final_answer') for m in models], set(FINAL_A[1:-1]), {'VALID'}) if use_final else False
    u_end = tally([field(m, 'U', 'whole_question') for m in models], set(FINAL_U[:2]), {'NOT_ANSWERABLE'}) if use_final else False
    u_steps = [tally([field(m, 'U', 'removed_steps', i) for m in models], {'SUPPORTED'}, {'NOT_SUPPORTED'})
               for i in pair.missing]
    c_steps = [tally([memory.get((m, i)) for m in models], {True}, {False}) if use_c else False for i in pair.missing]
    restored = [True if u is True or c is True else (False if u is False and c is False else None)
                for u, c in zip(u_steps, c_steps)]
    material_steps = True if all(u is True for u in u_steps) else (False if False in u_steps else None)
    all_recovered = all(v is True for v in restored)
    reasons = []
    if True in a_steps:
        reasons.append('A_chain')
    if a_end is True:
        reasons.append('A_final')
    if material_steps is True:
        reasons.append('U_material_steps')
    if u_end is True:
        reasons.append('U_material_whole')
    if all_recovered and any(u is not True and c is True for u, c in zip(u_steps, c_steps)):
        reasons.append('U_external_knowledge')
    if reasons:
        return 'exclude', reasons
    if None in a_steps or a_end is None or u_end is None or material_steps is None or False not in restored:
        return 'unresolved', []
    return 'retain', []


def whole_question(votes):
    a = {model: row['verdict'] for model, row in votes['A'].items()}
    u = {model: row['verdict'] for model, row in votes['U'].items()}
    a_counts, u_counts = Counter(a.values()), Counter(u.values())
    reasons = []
    if sum(a_counts[v] for v in ('NO_SUPPORTED_ANSWER', 'OTHER_ANSWER', 'AMBIGUOUS')) >= 2:
        reasons.append('A_whole_label')
    if u_counts['GOLD_ANSWER'] + u_counts['OTHER_ANSWER'] >= 2:
        reasons.append('U_whole_label')
    if reasons:
        return 'material_issue', reasons, a, u
    if a_counts['VALID'] >= 2 and u_counts['NOT_ANSWERABLE'] >= 2:
        return 'retain', [], a, u
    return 'review', ['no_majority'], a, u


RELATIONS = set('birthplace death_place citizenship residence headquarters geographic_location adjacency membership '
                'family_relationship creator publisher performer employer education cause start_date end_date event_date '
                'chronology numerical_value rank identity'.split())


def cases(pairs, sides, models, prompt):
    from .ballots import messages
    requests = {}
    for p, side in sides:
        pair = pairs[p]
        row = pair.a if side == 'A' else pair.u
        passages = pair.passages(side)
        body = messages(prompt, row['question'], passages)
        for model in models:
            requests[p, side, model] = body, passages
    return requests


def answer_key(answer):
    answer = norm(answer).replace('’', "'")
    answer = re.sub(r'(?<=\d),(?=\d{3}\b)', '', answer)
    answer = re.sub(r'^(the|a|an)\s+', '', answer)
    return answer.strip(' ."“”')


def answer_votes(rows):
    return Counter(key for r in rows if r and r['verdict'] == 'ANSWERABLE'
                   for key in {answer_key(a['answer']) for a in r['answers']} if key)


def missing_fact(row):
    if not row or row['verdict'] != 'INSUFFICIENT':
        return None
    entity, relation = row.get('missing_entity'), row.get('missing_relation')
    if not isinstance(entity, str) or not isinstance(relation, str) or relation not in RELATIONS:
        return None
    entity = answer_key(entity)
    if not entity or len(entity.split()) > 8 or entity in {'he', 'she', 'it', 'they', 'unknown', 'unspecified',
                                                          'person', 'subject', 'question', 'country', 'place', 'answer'}:
        return None
    return entity, relation


def examine(pairs, audit, initial_prompt, confirmation_prompt):
    primary = audit.collect('primary', cases(pairs, [(p, s) for p in pairs for s in ('A', 'U')], MODELS, initial_prompt))
    checks = {}
    for p in pairs:
        a = [primary[p, 'A', m]['result'] for m in MODELS]
        u = [primary[p, 'U', m]['result'] for m in MODELS]
        first_a = all(r and r['verdict'] == 'INSUFFICIENT' for r in a)
        first_u = {k for k, n in answer_votes(u).items() if n >= 2}
        if first_a:
            checks[p, 'A'] = None
        if first_u:
            checks[p, 'U'] = first_u
    confirmation = audit.collect('confirmation', cases(pairs, checks, REVIEWERS, confirmation_prompt))

    results = []
    for p in pairs:
        reasons = {}
        if (p, 'A') in checks:
            a = [missing_fact(confirmation[p, 'A', m]['result']) for m in REVIEWERS]
            if a[0] and a[0] == a[1]:
                reasons['A_missing_fact'] = {'entity': a[0][0], 'relation': a[0][1]}
        if (p, 'U') in checks:
            u = answer_votes([confirmation[p, 'U', m]['result'] for m in REVIEWERS])
            matches = sorted(k for k in checks[p, 'U'] if u[k] == len(REVIEWERS))
            if matches:
                reasons['U_supported_answer'] = matches
        results.append({'pair': p, 'decision': 'exclude' if reasons else 'retain', 'reasons': reasons,
                        'primary': {s: [primary[p, s, m] for m in MODELS] for s in ('A', 'U')},
                        'confirmation': {s: [confirmation[p, s, m] for m in REVIEWERS]
                                         for s in ('A', 'U') if (p, s) in checks}})
    return results

