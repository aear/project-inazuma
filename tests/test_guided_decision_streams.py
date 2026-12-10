from thought_processor import ThoughtProcessor
from benchmarks.benchmark_maintenance import cognition


def test_bounded_guided_decision_contract_and_disagreement():
    result=cognition('V2')
    assert all(row['correct'] for row in result['cases']),result


def test_full_finite_prefix_preserves_decision_scores_and_no_false_overflow():
    from historical_source import historical_module
    old=historical_module('thought_processor.py','75eca7ad4b12fe26c03a74eb252e835fa591758f').ThoughtProcessor()
    new=ThoughtProcessor();guidance={'memory':[{'content':{'reference':'fixture'},'confidence':.6}]}
    evidence=[{'option':'wait','source':'memory','weight':.3},{'option':'act','source':'memory','weight':.1}]
    a=old.guided_decision(['wait','act'],guidance,evidence=evidence)
    b=new.guided_decision(['wait','act'],guidance,evidence=evidence)
    for field in ['selected','scores','status','confidence','reason','modalities']:
        assert a['decision'][field]==b['decision'][field]
    assert not b['input_bounds']['evidence']['truncated']
    assert all(not v['truncated'] for v in b['input_bounds']['guidance'].values())


def test_exact_boundary_does_not_claim_more_evidence_exists():
    p=ThoughtProcessor();r=p.guided_decision(['wait'],{'memory':[{'content':'fixture'}]*16},evidence=[])
    assert r['input_bounds']['guidance']['memory']=={'admitted':16,'truncated':False}
    assert r['decision']['status']=='undecided'
