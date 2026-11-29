"""Voluntary RAM-only reasoning graphs and spatial sketches for own-code use.

No scheduler, evidence bus, durable queue, display window or action executor.
Opening a space needs no incoming stimulus. Thinking and disclosure are separate.
"""
from __future__ import annotations

from html import escape
from threading import RLock
import math
import sys

from private_thinking import PrivateThoughtSpace, PrivateThinkingError, _authority, _copy_value
from instruction_authority import InstructionAuthorityError


def _size(value):
    """Conservative allocation accounting on already validated built-ins."""
    total = sys.getsizeof(value)
    if type(value) is dict:
        for key, child in value.items():
            total += _size(key) + _size(child)
    elif type(value) in (list, tuple):
        for child in value:
            total += _size(child)
    return total


def _integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError('private reasoning limit outside supported range')
    return value


def _drawing(strokes):
    """A private vector sketch: at most 32 strokes, 256 points in total."""
    if type(strokes) not in (list, tuple) or len(strokes) > 32:
        raise ValueError('invalid private sketch')
    points = 0
    for stroke in strokes:
        if type(stroke) not in (list, tuple):
            raise ValueError('invalid private sketch')
        for point in stroke:
            points += 1
            if points > 256 or type(point) not in (list, tuple) or len(point) != 2:
                raise ValueError('invalid private sketch')
            for axis in point:
                if type(axis) not in (int, float) or not math.isfinite(axis) or not 0 <= axis <= 1:
                    raise ValueError('invalid private sketch')


class PrivateReasoningSpace:
    """Bounded own-code graph; thoughts can influence choices without disclosure.

    Every call is one chosen operation. Branches and revisions are pointers,
    never extra independent witnesses or automatic confidence improvements.
    The old one-state private workspace remains available separately.
    """
    __slots__ = ('__nodes', '__topic', '__next', '__closed', '__lock',
                 '__chunk_bytes', '__total_bytes', '__max_chunks', '__used')

    def __init__(self, *, code_authority, chunk_bytes=128*1024,
                 total_bytes=4*1024*1024, max_chunks=64):
        _authority(code_authority)
        self.__chunk_bytes = _integer(chunk_bytes, 1024, 1024*1024)
        self.__total_bytes = _integer(total_bytes, self.__chunk_bytes, 16*1024*1024)
        self.__max_chunks = _integer(max_chunks, 1, 256)
        self.__nodes = {}
        self.__topic = None
        self.__next = 1
        self.__closed = False
        self.__lock = RLock()
        self.__used = _size(None)

    def __repr__(self):
        return '<PrivateReasoningSpace>'

    def __reduce_ex__(self, protocol):
        raise TypeError('private reasoning spaces cannot be serialized')

    def __getstate__(self):
        raise TypeError('private reasoning spaces cannot be serialized')

    def __copy__(self):
        raise TypeError('private reasoning spaces cannot be copied')

    def __deepcopy__(self, memo):
        raise TypeError('private reasoning spaces cannot be copied')

    def __operate(self, request, authority):
        with self.__lock:
            failed = unauthorized = False
            try:
                _authority(authority)
                if self.__closed:
                    raise ValueError('closed')
                result = self.__dispatch(request)
            except InstructionAuthorityError:
                failed = unauthorized = True
            except Exception:
                failed = True
            if failed:
                request = result = authority = None
                if unauthorized:
                    raise InstructionAuthorityError('private reasoning requires local voluntary code authority')
                # Do not carry the private request or inner traceback into diagnostics.
                raise PrivateThinkingError('private reasoning operation could not complete')
            return result

    def __dispatch(self, request):
        action = request['action']
        if action == 'open':
            return None
        if action == 'begin':
            value = _copy_value(request['topic'], self.__chunk_bytes)
            size = _size(value)
            if size > self.__total_bytes:
                raise ValueError('capacity')
            self.__topic, self.__nodes, self.__used = value, {}, size
            # Keep IDs monotonic so references from a previous topic cannot alias.
            return None
        if action == 'read':
            node = request['node']
            if node is None:
                return {'topic': _copy_value(self.__topic, self.__chunk_bytes),
                        'chunks': [_copy_value(v, self.__chunk_bytes) for v in self.__nodes.values()]}
            _integer(node, 1, self.__next - 1)
            return _copy_value(self.__nodes[node], self.__chunk_bytes)
        if action == 'visualise':
            return self.__visualise()
        if action == 'selection':
            node = request['node']
            _integer(node, 1, self.__next - 1)
            row = self.__nodes[node]
            if row['kind'] != 'decision':
                raise ValueError('not a decision')
            return row['content']['decision']['selected']
        if action not in ('append', 'deliberate'):
            raise ValueError('unknown operation')
        if len(self.__nodes) >= self.__max_chunks:
            raise ValueError('capacity')
        parents = request['parents']
        if type(parents) not in (tuple, list) or len(parents) > 16:
            raise ValueError('invalid parents')
        parents = tuple(parents)
        for parent in parents:
            if type(parent) is not int or parent not in self.__nodes:
                raise ValueError('unknown parent')
        if len(set(parents)) != len(parents):
            raise ValueError('duplicate parent')
        label = request['label']
        if type(label) is not str or len(label) > 128:
            raise ValueError('invalid label')
        kind = request.get('kind', 'decision')
        if type(kind) is not str or not kind or len(kind) > 32:
            raise ValueError('invalid kind')
        strokes = request.get('sketch', ())
        _drawing(strokes)
        if action == 'deliberate':
            # Reuse the existing private ELM pass; never return its thought trace
            # through the ordinary inspectable ThoughtProcessor route.
            with PrivateThoughtSpace(code_authority=request['authority'],
                                     max_bytes=self.__chunk_bytes) as inner:
                inner.deliberate(request['options'], request['guidance'],
                                 evidence=request['evidence'],
                                 minimum_score=request['minimum_score'],
                                 tie_margin=request['tie_margin'],
                                 code_authority=request['authority'])
                content = inner.recall(code_authority=request['authority'])
        else:
            content = request['content']
            if kind == 'decision':
                raise ValueError('decisions require the reasoning entrypoint')
        row = _copy_value({'id': self.__next, 'parents': parents, 'kind': kind,
                           'label': label, 'content': content, 'sketch': strokes}, self.__chunk_bytes)
        cost = _size(row) + 128  # also reserve graph index overhead per chunk
        if self.__used + cost > self.__total_bytes:
            raise ValueError('capacity')
        self.__nodes[self.__next] = row
        self.__used += cost
        self.__next += 1
        return row['id']

    def begin(self, topic=None, *, code_authority):
        """Choose a new space, including without input; no automatic generation."""
        try:
            return self.__operate({'action': 'begin', 'topic': topic}, code_authority)
        finally:
            topic = None

    def append(self, content=None, *, parents=(), kind='thought', label='',
               sketch=(), code_authority):
        """Retain one chosen chunk. Parents may branch, join, or mark a revision.

        No semantic interpretation, language requirement, or implicit certainty.
        """
        try:
            return self.__operate({'action': 'append', 'content': content,
                'parents': parents, 'kind': kind, 'label': label, 'sketch': sketch}, code_authority)
        finally:
            content = parents = kind = label = sketch = None

    def deliberate(self, options, guidance, *, evidence, parents=(), label='',
                   minimum_score=0.0, tie_margin=0.05, code_authority):
        """One chosen decision pass; return only a local chunk ID, no action."""
        try:
            return self.__operate({'action': 'deliberate', 'options': options,
                'guidance': guidance, 'evidence': evidence, 'parents': parents,
                'label': label, 'minimum_score': minimum_score, 'tie_margin': tie_margin,
                'authority': code_authority}, code_authority)
        finally:
            options = guidance = evidence = parents = label = None
            minimum_score = tie_margin = None

    def read(self, node=None, *, code_authority):
        """Own-code copy: choose none, part, or all for later voluntary sharing."""
        try:
            return self.__operate({'action': 'read', 'node': node}, code_authority)
        finally:
            node = None

    def selection(self, node, *, code_authority):
        """Let a decision influence own code without exporting its rationale.

        A returned option grants no tool authority and is not dispatched here.
        None preserves an unresolved decision, defer, or silence.
        """
        try:
            return self.__operate({'action': 'selection', 'node': node}, code_authority)
        finally:
            node = None

    def visualise(self, *, code_authority):
        """Private structured scene plus in-memory SVG; never open a public UI."""
        return self.__operate({'action': 'visualise'}, code_authority)

    def __visualise(self):
        nodes, edges, depth, lanes = [], [], {}, {}
        for row in self.__nodes.values():
            level = max((depth[p] + 1 for p in row['parents']), default=0)
            lane = lanes.get(level, 0)
            lanes[level] = lane + 1
            depth[row['id']] = level
            node = {'id': row['id'], 'x': 32 + level*240, 'y': 32 + lane*160,
                    'label': row['label'], 'sketch': _copy_value(row['sketch'], self.__chunk_bytes)}
            nodes.append(node)
            edges.extend({'from': p, 'to': row['id']} for p in row['parents'])
        width = max((n['x'] + 224 for n in nodes), default=256)
        height = max((n['y'] + 144 for n in nodes), default=176)
        svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">']
        index = {n['id']: n for n in nodes}
        for e in edges:
            a, b = index[e['from']], index[e['to']]
            svg.append(f'<line x1="{a["x"]+200}" y1="{a["y"]+60}" '
                       f'x2="{b["x"]}" y2="{b["y"]+60}" stroke="#7188a1"/>')
        for n in nodes:
            x, y = n['x'], n['y']
            # Labels are chosen separately. Content is never summarised/interpreted.
            label = escape(''.join(c for c in n['label']
                                   if 32 <= ord(c) <= 0xD7FF or 0xE000 <= ord(c) <= 0xFFFD
                                   or 0x10000 <= ord(c) <= 0x10FFFF))
            svg.append(f'<rect x="{x}" y="{y}" width="200" height="120" rx="12" '
                       'fill="#142338" stroke="#84c8db"/>')
            svg.append(f'<defs><clipPath id="label-{n["id"]}"><rect x="{x+8}" y="{y+4}" '
                       'width="184" height="24"/></clipPath></defs>')
            svg.append(f'<text x="{x+8}" y="{y+22}" fill="#e9f1ff" font-size="12" '
                       f'clip-path="url(#label-{n["id"]})">{n["id"]}: {label}</text>')
            for stroke in n['sketch']:
                points = ' '.join(f'{x+8+float(p[0])*184:.3f},{y+32+float(p[1])*80:.3f}' for p in stroke)
                svg.append(f'<polyline points="{points}" fill="none" stroke="#a8dfb7"/>')
        svg.append('</svg>')
        return {'schema': 'ina.private_reasoning_scene/V1', 'nodes': nodes,
                'edges': edges, 'svg': ''.join(svg)}

    def forget(self, *, code_authority):
        self.begin(code_authority=code_authority)

    def close(self):
        with self.__lock:
            self.__nodes.clear()
            self.__topic = None
            self.__used = 0
            self.__closed = True

    def __enter__(self):
        self.__operate({'action': 'open'}, self.__owner_authority())
        return self

    @staticmethod
    def __owner_authority():
        from instruction_authority import LOCAL_VOLUNTARY_CODE_AUTHORITY
        return LOCAL_VOLUNTARY_CODE_AUTHORITY

    def __exit__(self, exc_type, exc, traceback):
        self.close()
