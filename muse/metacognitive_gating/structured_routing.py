"""Stable source references and independently recoverable structured routes."""
import hashlib
from copy import deepcopy
import json
import re


class MetacognitiveDiagnosisError(RuntimeError):
    """No executable route exists while configured modules remain undiagnosed."""


class EvidenceReferenceError(ValueError):
    """A complete judgment has an invalid evidence reference, not a new decision."""

    def __init__(self, message, code):
        super().__init__(message)
        self.code = code


class NonexistentProseReferenceError(ValueError):
    """Frozen prose names a nonexistent source and must be reassessed."""

    code = 'nonexistent_prose_reference'


def evidence_repair_context(originals, registry, window_summary):
    """Index existing sources for named tasks without filling or changing citations.

    A matching task only locates evidence: the model must still inspect it and
    may decline repair. Unsampled window tasks deliberately have empty lists.
    """
    tasks = {str(row.get('task_id') or '')
             for row in (window_summary or {}).get('task_outcomes', [])}
    tasks.update(tid for row in registry.values() for tid in row['task_ids'])
    result = {}
    for key, original in originals.items():
        reason = original.get('reason', '')
        mentioned = {}
        for tid in sorted(tasks - {''}):
            if not re.search(r'(?<!\w)' + re.escape(tid) + r'(?!\w)', reason):
                continue
            mentioned[tid] = {kind: [eid for eid, row in registry.items()
                if row['kind'] == kind and tid in row['task_ids']]
                for kind in ('evaluation_context', 'evaluation_trajectory')}
        result[key] = {'mentioned_tasks': mentioned,
            'mentioned_evidence_ids': {eid: registry[eid]['task_ids'] if eid in registry else []
                for eid in sorted(set(re.findall(r'\bev_[a-zA-Z0-9_]+', reason)))}}
    return result


def evidence_patch_schema(schema, originals):
    """Restrict selected routes to reference edits; null explicitly declines repair."""
    schema = deepcopy(schema)
    for key in originals:
        ids = schema['properties']['routes']['properties'][key]['properties']['evidence_ids']
        schema['properties']['routes']['properties'][key] = {
            'type': 'object', 'additionalProperties': False,
            'required': ['evidence_ids'],
            'properties': {'evidence_ids': {'anyOf': [ids, {'type': 'null'}]}},
        }
    return schema


def apply_evidence_patch(original, patch, registry):
    if not isinstance(patch, dict) or set(patch) != {'evidence_ids'}:
        raise ValueError('evidence_patch_may_only_change_evidence_ids')
    if patch['evidence_ids'] is None:
        raise ValueError('cannot_support_original_judgment')
    if not isinstance(patch['evidence_ids'], list) or not all(isinstance(eid, str) for eid in patch['evidence_ids']):
        raise ValueError('evidence_patch_requires_string_list')
    # The model may return only the missing task's citations. Preserve existing
    # registered deployment references; never silently filter invalid NEW IDs.
    previous = original.get('evidence_ids')
    previous = previous if isinstance(previous, list) else []
    retained = [eid for eid in previous if isinstance(eid, str)
                and eid in registry and registry[eid]['kind'] in ('evaluation_context', 'evaluation_trajectory')]
    return {**deepcopy(original), 'evidence_ids': list(dict.fromkeys(retained + patch['evidence_ids']))}


def build_evidence_registry(case_inputs, learning_evidence=None):
    registry = {}

    def add(kind, task_ids, text, **metadata):
        if not text.strip():
            return
        task_ids = sorted(set(task_ids))
        stable_text = re.sub(r'^### Case \d+ - Task:', '### Task:', text)
        identity = json.dumps([kind, task_ids, stable_text], ensure_ascii=False)
        eid = 'ev_' + hashlib.sha256(identity.encode()).hexdigest()[:20]
        registry[eid] = {'kind': kind, 'task_ids': task_ids, 'text': text, **metadata}

    for case in case_inputs:
        context, separator, trajectory = case['rendered'].partition('Last Interactions:\n')
        add('evaluation_context', [case['task_id']], context)
        if separator:
            # Preserve each action together with its following feedback.
            for part in re.split(r'(?=^\[\d+ ASSISTANT\]:)', trajectory, flags=re.MULTILINE):
                add('evaluation_trajectory', [case['task_id']], part)
    return registry


def render_registry(registry):
    return '\n\n'.join(f"[Evidence ID: {eid}; tasks: {', '.join(row['task_ids'])}; source: {row['kind']}]\n{row['text']}"
                       for eid, row in registry.items())


def routing_schema(targets, evidence_ids, source_experience_ids=None):
    detail = {'type': 'object', 'additionalProperties': False,
              'required': ['enabled', 'reason', 'evidence_ids'],
              'properties': {'enabled': {'type': 'boolean'},
                             'reason': {'type': 'string', 'minLength': 1},
                             'evidence_ids': {'type': 'array', 'items': {
                                 'type': 'string', 'enum': list(evidence_ids)}}}}
    properties = {key: deepcopy(detail) for key in targets}
    if 'evolve_principle' in properties:
        principle = properties['evolve_principle']
        principle['required'].append('source_experience_ids')
        items = {'type': 'string'}
        if source_experience_ids:
            items['enum'] = list(source_experience_ids)
        principle['properties']['source_experience_ids'] = {'type': 'array', 'items': items}
    return {'type': 'object', 'additionalProperties': False, 'required': ['routes'],
            'properties': {'routes': {'type': 'object', 'additionalProperties': False,
                                      'required': list(targets),
                                      'properties': properties}}}


def decode_route_objects(raw):
    """Read complete route values, including a safely decodable truncated prefix."""
    text = str(raw).rsplit('</think>', 1)[-1].strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*', '', text).removesuffix('```').strip()
    decoder = json.JSONDecoder()
    routes = {}
    pos = 0

    def whitespace():
        nonlocal pos
        while pos < len(text) and text[pos].isspace():
            pos += 1

    def consume(char):
        nonlocal pos
        whitespace()
        if pos >= len(text) or text[pos] != char:
            raise ValueError('Incomplete structured routing')
        pos += 1

    try:
        consume('{')
        whitespace()
        key, pos = decoder.raw_decode(text, pos)
        if key != 'routes':
            # Also accept fully formed objects with legacy metadata preceding routes.
            return json.loads(text)['routes']
        consume(':')
        consume('{')
        while True:
            whitespace()
            if pos < len(text) and text[pos] == '}':
                break
            key, pos = decoder.raw_decode(text, pos)
            consume(':')
            whitespace()
            value, pos = decoder.raw_decode(text, pos)
            if key in routes:
                routes[key] = None  # Duplicate decisions are ambiguous.
            else:
                routes[key] = value
            whitespace()
            if pos < len(text) and text[pos] == '}':
                break
            consume(',')
    except (ValueError, KeyError, TypeError):
        pass
    return routes


def validate_route(key, detail, registry, window_summary=None):
    required = {'enabled', 'reason', 'evidence_ids'}
    if key == 'evolve_principle':
        required.add('source_experience_ids')
    if not isinstance(detail, dict) or set(detail) != required:
        raise ValueError(f'{key}: missing or invalid route fields')
    if type(detail['enabled']) is not bool or not isinstance(detail['reason'], str) or not detail['reason'].strip():
        raise ValueError(f'{key}: boolean decision and non-empty reason required')
    # Decide whether reference-only repair is safe only after checking all
    # independent judgment fields and prerequisite/closure constraints.
    sources = []
    if key == 'evolve_principle':
        sources = detail['source_experience_ids']
        if not isinstance(sources, list) or not all(isinstance(aid, str) for aid in sources):
            raise ValueError('Principle source_experience_ids must be a string list')
        support = (window_summary or {}).get('principle_support', {})
        if any(aid not in support for aid in sources):
            raise ValueError('Principle source experience is not supported by the sampled deployment window')
        if detail['enabled']:
            if not sources:
                raise ValueError('Principle requires source experiences, not shared errors alone')
    if not detail['enabled'] and key != 'evolve_model':
        reason = detail['reason'].strip().lower()
        if key == 'evolve_principle' and re.fullmatch(
            r'(?:disabled because |keep principle disabled because )?'
            r'(?:there are )?no (?:promotion[_ -]eligible (?:training )?|eligible training )'
            r'(?:assets|sources|experiences)(?: (?:are |were )?(?:available|provided))?[.!]?', reason
        ):
            raise ValueError('Principle closure must assess visible Experience promotion support, not hidden training promotion eligibility')
        # Only check standalone, unambiguous global claims. Task-scoped absence,
        # negation, and complex prose need model assessment, not keyword matching.
        # This deliberately does not validate every natural-language inference.
        for kind in ('experience', 'principle', 'tool'):
            if re.fullmatch(
                rf'no (?:symbolic )?{kind}(?:s| assets)? (?:were |was |are |is )?(?:emitted|exposed)'
                r'(?: (?:anywhere )?in (?:the |this |the current )?(?:deployment )?window)?[.!]?', reason
            ):
                if (window_summary or {}).get('exposure', {}).get(kind):
                    raise ValueError(f'{key}: absence claim contradicts observed {kind} exposure in the window')
    # A nonexistent pointer inside frozen prose cannot be repaired by adding
    # citations. Reassess the judgment before classifying any binding errors.
    for eid in re.findall(r'\bev_[a-zA-Z0-9_]+', detail['reason']):
        if eid not in registry:
            raise NonexistentProseReferenceError(f'{key}: reason cites nonexistent evidence ID {eid}; reassess the reason')
    exposure = (window_summary or {}).get('exposure', {})
    for claimed, aid in re.findall(
        r'\b(?:exposed|existing|retrieved|selected|deployed)\s+(experience|principle|tool)\s*\([`\"\']?([\w-]+)[`\"\']?\)',
        detail['reason'], re.I,
    ):
        actual = [kind for kind, assets in exposure.items() if aid in assets]
        if actual and claimed.lower() not in actual:
            raise ValueError(f'{key}: asset type mismatch for {aid}: observed {actual}, claimed {claimed}')
    ids = detail['evidence_ids']
    if not isinstance(ids, list) or not all(isinstance(eid, str) for eid in ids):
        raise EvidenceReferenceError(f'{key}: evidence_ids must be a string list', 'invalid_evidence_list')
    if detail['enabled'] and not ids:
        raise EvidenceReferenceError(f'{key}: enabled without evidence', 'missing_evidence')
    if not detail['enabled'] and key != 'evolve_model' and registry and not ids:
        raise EvidenceReferenceError(f'{key}: disabled symbolic decision must cite window evidence, including when evidence is insufficient', 'missing_evidence')
    evidence = []
    for eid in dict.fromkeys(ids):
        if eid not in registry:
            raise EvidenceReferenceError(f'{key}: unknown evidence ID {eid}', 'unknown_evidence_id')
        row = registry[eid]
        if row['kind'] not in ('evaluation_context', 'evaluation_trajectory'):
            raise ValueError(f'{key}: only deployment-window evidence is allowed')
        evidence.append({'evidence_id': eid, **row})
    task_ids = sorted({tid for row in evidence for tid in row['task_ids']})
    # Check concrete references even when the route is closed. Prose is not a
    # substitute for registered evidence and must not smuggle in fabricated IDs.
    for eid in re.findall(r"\bev_[a-zA-Z0-9_]+", detail['reason']):
        if eid not in registry or eid not in ids:
            raise EvidenceReferenceError(f'{key}: reason cites an unbound evidence ID {eid}', 'unbound_evidence_id')
    for task in (window_summary or {}).get('task_outcomes', []):
        tid = str(task.get('task_id') or '')
        if tid and re.search(r'(?<!\w)' + re.escape(tid) + r'(?!\w)', detail['reason']) and tid not in task_ids:
            raise EvidenceReferenceError(f'{key}: reason mentions task {tid} without bound task evidence', 'unbound_task')
    if key == 'evolve_principle' and detail['enabled']:
        action_tasks = {tid for row in evidence if row['kind'] == 'evaluation_trajectory'
            and re.search(r'^\[\d+ ASSISTANT\]:', row['text'], re.M)
            and re.search(r'^\[\d+ (?:USER|TOOL)\]:', row['text'], re.M)
            for tid in row['task_ids']}
        for aid in sources:
            if len(action_tasks.intersection(support[aid]['task_ids'])) < 2:
                raise ValueError(f'Principle source {aid} needs cited action/feedback support from two distinct exposed tasks')
    result = {'enabled': detail['enabled'], 'reason': detail['reason'].strip(),
            'evidence_ids': list(dict.fromkeys(ids)), 'evidence_task_ids': task_ids,
            'evidence': evidence}
    if key == 'evolve_principle':
        result['source_experience_ids'] = list(dict.fromkeys(sources))
    return result
