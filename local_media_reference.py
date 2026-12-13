"""Chosen local MP4/WAV discovery. Filenames suggest identity; they do not prove it.

No network, media decoding, playback, persistent index or learned-state writes.
"""
from __future__ import annotations
import re
import unicodedata
from pathlib import PurePath

SUFFIXES = {'.mp4': 'video', '.wav': 'audio'}
MAX_TITLE = 512


def title_key(title):
    if type(title) is not str or not title.strip() or len(title) > MAX_TITLE:
        raise ValueError('title must contain 1..512 characters')
    text = unicodedata.normalize('NFKC', title).casefold()
    text = re.sub(r'^\s*ina\s+sings\s*[:：-]\s*', '', text)
    return tuple(re.findall(r'[^\W_]+', text, re.UNICODE))


def _evidence(query, label):
    words = title_key(label)
    if words == query:
        return 'normalized_title_equal'
    # Similar names are only browsing hints. Do not erase remix/live/stem labels.
    q, w = set(query), set(words)
    if q and len(q & w) / len(q | w) >= .6:
        return 'partial_title_overlap'
    return None


def local_media_options(fs, title, *, directory='', source_url=None):
    """Read at most 256 root entries + four matching folders of 64 entries.

    A caller may choose another directory later. An incomplete prefix is never
    advertised as a complete search, and missing matches never trigger the net.
    """
    query = title_key(title)
    if not query:raise ValueError('title needs letters or numbers')
    if type(directory) is not str or len(directory)>2048:
        raise ValueError('bounded relative directory required')
    if source_url is not None and (type(source_url) is not str or len(source_url)>2048 or
            not re.fullmatch(r'https?://[^\s<>]+', source_url)):
        raise ValueError('optional opaque HTTP(S) source URL required')
    pages=[];matches=[];directories=[];errors=[];inspected=0
    def admit(where, limit, parent_evidence=None):
        nonlocal inspected
        page=fs.list_bounded('music', where, limit=limit)
        inspected+=page['inspected']
        pages.append({'directory':where,'complete':page['complete'],'inspected':page['inspected']})
        for row in page['entries']:
            path=str(PurePath(where)/row['name'])
            if row['directory']:
                evidence=_evidence(query,row['name'])
                if evidence:directories.append({'path':path,'evidence':evidence})
                continue
            suffix=PurePath(row['name']).suffix.lower()
            if suffix not in SUFFIXES or row['size_bytes'] is None:continue
            evidence=_evidence(query,PurePath(row['name']).stem)
            if evidence:
                matches.append({'drive':'music','path':path,'media_kind':SUFFIXES[suffix],
                    'size_bytes':row['size_bytes'],'evidence':evidence,
                    'directory_evidence':parent_evidence,'identity_verified':False})
    admit(directory,256)
    # Only exact normalised directory names merit bounded child inspection.
    exact=[d for d in directories if d['evidence']=='normalized_title_equal']
    for folder in exact[:4]:
        try:admit(folder['path'],64,folder['evidence'])
        except (OSError,ValueError) as exc:
            errors.append({'directory':folder['path'],'error_type':type(exc).__name__})
    return {'schema':'ina.local_media_options/V1','title':title,'source_url':source_url,
        'title_source':'caller supplied; not authenticated against URL',
        'matches':matches,'directory_options':directories,'pages':pages,'errors':errors,
        'inspected_entries':inspected,'coverage_complete':False,
        'listed_pages_complete':all(p['complete'] for p in pages) and len(exact)<=4 and not errors,
        'scope':'bounded directory prefixes and at most four exact-title child folders; not a recursive library search',
        'choices':['inspect_local_candidate','browse_directory','defer','decline'],
        'automatic_selection':False,'playback_started':False,'network_accessed':False,
        'identity_note':'filename similarity only; versions and alternatives retained',
        'learning_permission':'not inferred from a title, URL or filename'}
