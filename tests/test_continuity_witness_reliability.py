import os
from unittest import SkipTest
if os.environ.get('INA_OFFLINE_CONTINUITY_LANGUAGE_TESTS')!='1':
    raise SkipTest('continuity boundary fixtures require verified full shutdown')
from copy import deepcopy
from pathlib import Path
import json
from continuity_recall import ContinuityRecallCoordinator
from continuity_manager import ContinuityManager,FragmentFingerprint


def row(identifier='same',source='episode',kind='episodic',summary='garden plan',confidence=0.8):
    return {'id':identifier,'source':source,'memory_type':kind,'summary':summary,'confidence':confidence}


def test_candidate_iterator_is_bounded_before_materialization(tmp_path):
    used=[]
    def inputs():
        for i in range(65):
            if i==64:raise AssertionError('read beyond candidate budget')
            used.append(i);yield row(str(i))
    r=ContinuityRecallCoordinator('Fixture',tmp_path).arbitrate('garden',inputs())
    assert used==list(range(64)) and r['observations_admitted']==64


def test_equal_local_ids_from_independent_sources_are_preserved(tmp_path):
    values=[row(),row(source='emotion',kind='emotional')];before=deepcopy(values)
    r=ContinuityRecallCoordinator('Fixture',tmp_path).arbitrate('garden',values)
    assert len(r['selected'])==2
    assert len({r['witness_key'] for r in r['selected']})==2
    assert len(r['relationships']['witnesses'])==2 and values==before


def test_exact_duplicates_do_not_amplify_relationship_support(tmp_path):
    a=row('episode');b=row('affect','emotion','emotional')
    c=ContinuityRecallCoordinator('Fixture',tmp_path)
    first=c.arbitrate('garden',[a,b]);second=c.arbitrate('garden',[a,b,deepcopy(b)])
    scores=lambda p:{x['reference']['id']:x['relationship_support'] for x in p['selected']}
    assert scores(first)==scores(second)
    assert second['duplicate_observations']==1


def test_conflicting_versions_are_retained_as_unresolved_not_extra_votes(tmp_path):
    values=[row(summary='garden is safe'),row(summary='garden is unsafe'),row('other','emotion','emotional')]
    before=deepcopy(values);r=ContinuityRecallCoordinator('Fixture',tmp_path).arbitrate('garden',values)
    assert all(x['reference']['id']!='same' for x in r['selected'])
    assert r['unresolved_witnesses'][0]['variant_count']==2 and values==before
    conflict=[v for v in r['relationships']['witnesses'].values() if v['reference']['id']=='same'][0]
    assert conflict['unresolved_variants'] and conflict['confidence'] is None


def test_zero_and_nonfinite_confidence_are_not_promoted(tmp_path):
    c=ContinuityRecallCoordinator('Fixture',tmp_path)
    for confidence,expected in [(0,0.0),(float('nan'),0.5),(float('inf'),0.5)]:
        r=c.arbitrate('garden',[row(confidence=confidence)])
        assert r['selected'][0]['source_confidence']==expected


def test_equal_content_keeps_two_minimum_boot_witnesses(tmp_path):
    m=ContinuityManager('Fixture',memory_root=tmp_path)
    fps=[FragmentFingerprint('a','equal','same summary',[],None,'long',['identity_preferences'],'fragments/long/a.json'),
         FragmentFingerprint('b','equal','same summary',[],None,'long',['active_goals'],'fragments/long/b.json')]
    core=m._build_minimum_boot_core(fps,{'dimensions':m._baseline_dimensions(fps)})
    ids={x['id'] for x in core['anchors']}
    assert ids=={'a','b'}
    assert all(identifier in ids for references in core['dimension_anchors'].values() for identifier in references)


def test_long_source_labels_with_shared_prefix_do_not_collapse(tmp_path):
    a='x'*170+'a';b='x'*170+'b'
    r=ContinuityRecallCoordinator('Fixture',tmp_path).arbitrate('garden',[row(source=a),row(source=b)])
    assert len({x['source'] for x in r['selected']})==2


def test_action_plan_keeps_namespaced_identity_and_zero_continuation(tmp_path):
    c=ContinuityRecallCoordinator('Fixture',tmp_path)
    result=c.recall('garden',[row()])
    plan=json.loads(Path(result['action_path']).read_text())
    assert plan['selected'][0]['witness_key'].startswith('witness:')
    assert c.experience_engine.load_cycle(result['cycle_id'])['autonomous_continuation_budget']==0


def test_failed_ledger_read_cannot_replace_retained_evidence(tmp_path):
    c=ContinuityRecallCoordinator('Fixture',tmp_path)
    c.relationship_path.write_bytes(b'{broken retained ledger')
    before=c.relationship_path.read_bytes()
    try:c.arbitrate('garden',[row()])
    except (ValueError,UnicodeError):pass
    else:raise AssertionError('invalid ledger must defer')
    assert c.relationship_path.read_bytes()==before


def test_per_witness_tag_iterator_is_bounded(tmp_path):
    def tags():
        for i in range(13):
            if i==12:raise AssertionError('read past tag budget')
            yield 'garden'
    candidate=row();candidate['tags']=tags()
    r=ContinuityRecallCoordinator('Fixture',tmp_path).arbitrate('garden',[candidate])
    assert len(r['selected'][0]['tags'])==12


def test_oversized_ledger_is_preserved_without_rewrite(tmp_path,monkeypatch):
    import continuity_recall as module
    monkeypatch.setattr(module,'MAX_RELATIONSHIP_BYTES',64)
    c=ContinuityRecallCoordinator('Fixture',tmp_path);c.relationship_path.write_bytes(b' '*65)
    try:c.arbitrate('garden',[row()])
    except ValueError:pass
    else:raise AssertionError('oversized ledger must defer')
    assert c.relationship_path.read_bytes()==b' '*65


def test_unavailable_ledger_symlink_is_not_replaced_by_empty_state(tmp_path):
    c=ContinuityRecallCoordinator('Fixture',tmp_path)
    target=tmp_path/'unavailable-target.json';c.relationship_path.symlink_to(target)
    try:c.arbitrate('garden',[row()])
    except OSError:pass
    else:raise AssertionError('missing target must defer')
    assert c.relationship_path.is_symlink() and not target.exists()


def test_same_record_exposed_by_two_stores_is_not_extra_support(tmp_path):
    a=row('shared','episode','episodic');b=row('shared','compact_core','identity')
    a['path']=b['path']='fragments/long/shared.json'
    before=deepcopy([a,b]);r=ContinuityRecallCoordinator('Fixture',tmp_path).arbitrate('garden',[a,b])
    assert len(r['selected'])==1 and len(r['relationships']['witnesses'])==2
    assert all(x['relationship_support']==0 for x in r['selected']) and [a,b]==before
