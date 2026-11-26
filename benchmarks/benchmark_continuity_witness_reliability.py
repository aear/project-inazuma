"""Offline synthetic witness reliability; no real continuity or source payloads."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from copy import deepcopy
BASELINE='a619aef843560ad253d5d2ae31eb76aaacbed8fa'


def assess(version, *, storage_root=None):
    if os.environ.get('INA_OFFLINE_CONTINUITY_LANGUAGE_TESTS')!='1':
        return {'correct':0,'total':0,'cases':[],'status':'blocked','baseline_revision':BASELINE if version=='V1' else None}
    if version=='V1':
        from historical_source import historical_module
        recall=historical_module('continuity_recall.py',BASELINE)
        manager=historical_module('continuity_manager.py',BASELINE)
    else:
        import continuity_recall as recall
        import continuity_manager as manager
    rows=[]
    def add(name,component,ok):rows.append({'case':name,'component':component,'correct':bool(ok)})
    def row(identifier='same',source='episode',kind='episodic',confidence=0.8,summary='garden plan'):
        return {'id':identifier,'source':source,'memory_type':kind,'confidence':confidence,'summary':summary}
    with TemporaryDirectory(prefix='continuity-witness-fixture-',dir=storage_root) as directory:
        root=Path(directory)
        c=recall.ContinuityRecallCoordinator('Fixture',root/'recall')
        used=[]
        def stream():
            for i in range(65):
                if i==64:raise RuntimeError('fixture detects read past candidate ceiling')
                used.append(i);yield row(str(i))
        try:c.arbitrate('garden',stream());bounded=used==list(range(64))
        except RuntimeError:bounded=False
        add('candidate budget is enforced before materialization','resources',bounded)
        values=[row(),row(source='emotion',kind='emotional')];before=deepcopy(values)
        p=c.arbitrate('garden',values)
        add('source-local identifiers preserve both witnesses','identity',len(p['relationships']['witnesses'])>=2 and len(p['selected'])==2 and len({x.get('witness_key') for x in p['selected']})==2)
        add('source payloads are not rewritten','source_preservation',values==before)
        add('typed witness diversity is retained','diversity',{x['memory_type'] for x in p['selected']}=={'episodic','emotional'})
        links=p['relationships']['links']
        add('relationship endpoints distinguish equal local IDs','identity',bool(links) and any(x.get('from_witness') and x.get('from_witness')!=x.get('to_witness') for x in links))
        a=row('a');b=row('b','emotion','emotional')
        p=c.arbitrate('garden',[a,b]);q=c.arbitrate('garden',[a,b,deepcopy(b)])
        support=lambda plan:{x['reference']['id']:x['relationship_support'] for x in plan['selected']}
        add('repetition is not extra relationship support','independence',support(p)==support(q))
        p=c.arbitrate('garden',[row(confidence=0)])
        add('zero source confidence stays zero','confidence',p['selected'][0]['source_confidence']==0)
        p=c.arbitrate('garden',[row(confidence=float('nan'))])
        add('nonfinite confidence is not promoted to certainty','confidence',p['selected'][0]['source_confidence']==0.5)
        p=c.arbitrate('garden',[row(summary='garden safe'),row(summary='garden unsafe')])
        add('conflicting variants remain unresolved','uncertainty',not p['selected'] and bool(p.get('unresolved_witnesses')))
        aliases=[row('shared','episode','episodic'),row('shared','compact_core','identity')]
        for item in aliases:item['path']='fragments/long/shared.json'
        alias_plan=c.arbitrate('garden',aliases)
        add('same backing record does not become independent evidence','independence',len(alias_plan['selected'])==1 and all(x['relationship_support']==0 for x in alias_plan['selected']))
        c.relationship_path.write_bytes(b'{retained broken fixture')
        prior=c.relationship_path.read_bytes()
        try:c.arbitrate('garden',[row()])
        except (ValueError,UnicodeError):pass
        add('unreadable ledger is retained without fresh overwrite','persistence',c.relationship_path.read_bytes()==prior)
        c.relationship_path.unlink()
        target=root/'unavailable-ledger.json';c.relationship_path.symlink_to(target)
        try:c.arbitrate('garden',[row()])
        except OSError:pass
        add('missing ledger target cannot overwrite its symlink','persistence',c.relationship_path.is_symlink() and not target.exists())
        m=manager.ContinuityManager('Fixture',memory_root=root/'boot')
        fps=[manager.FragmentFingerprint('a','equal','same',[],None,'long',['identity_preferences'],'fragments/long/a.json'),
             manager.FragmentFingerprint('b','equal','same',[],None,'long',['active_goals'],'fragments/long/b.json')]
        core=m._build_minimum_boot_core(fps,{'dimensions':m._baseline_dimensions(fps)})
        add('equal content retains independent boot anchors','boot_continuity',{x['id'] for x in core['anchors']}=={'a','b'})
        limited=m._build_minimum_boot_core(fps,{'dimensions':m._baseline_dimensions(fps)},max_anchors=1)
        add('boot anchor ceiling is still respected','resources',len(limited['anchors'])==1)
    return {'correct':sum(r['correct'] for r in rows),'total':len(rows),'cases':rows,
            'baseline_revision':BASELINE if version=='V1' else None,
            'scope':'synthetic federation and boot-anchor reliability; not identity, subjective continuity or real memory health'}
