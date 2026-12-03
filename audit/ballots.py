import json
from .rules import quote_in


VERDICTS = {'ANSWERABLE', 'AMBIGUOUS', 'INSUFFICIENT', 'UNCLEAR'}


def messages(system, question, passages):
    context = '\n\n'.join(f'[{i}] {title}\n{text}' for i, (title, text) in passages.items())
    return system, f'Question: {question}\n\nPassages:\n{context}'


def parse(visible, passages):
    result = json.loads(visible)
    verdict, answers = result['verdict'], result['answers']
    if verdict not in VERDICTS or not isinstance(answers, list):
        raise ValueError('Invalid verdict or answer list')
    if not isinstance(result['reason'], str) or not result['reason'].strip():
        raise ValueError('Missing reason')
    if verdict == 'INSUFFICIENT' and (not isinstance(result['missing_link'], str) or not result['missing_link'].strip()):
        raise ValueError('Missing the needed fact')
    if verdict in ('INSUFFICIENT', 'UNCLEAR') and answers:
        raise ValueError('Unexpected answer')
    if (verdict == 'ANSWERABLE' and not answers) or (verdict == 'AMBIGUOUS' and len(answers) < 2):
        raise ValueError('Missing answer alternatives')
    for answer in answers:
        if not isinstance(answer['answer'], str) or not answer['answer'].strip() or not answer['evidence']:
            raise ValueError('Missing cited answer')
        for cite in answer['evidence']:
            title, text = passages[cite['passage']]
            if not quote_in(cite['quote'], f'{title}\n{text}'):
                raise ValueError('Quote absent from cited passage')
    return result

