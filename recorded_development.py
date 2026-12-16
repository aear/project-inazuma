"""Chosen journal witnesses supplement fragment anchors without certifying a mind.

Only explicit developmental records participate, never private thought contents.
"""
from copy import deepcopy


def attach_recorded_development(core, snapshot):
    result=deepcopy(core)
    result['recorded_development']=snapshot
    # Recovery through the journal is distinct from tagged fragment coverage.
    recovered=[]
    for dimension,page in snapshot.get('dimensions',{}).items():
        if any(row['state'] in {'open','deferred'} for row in page['records']):recovered.append(dimension)
    result['journal_recoverable_dimensions']=recovered
    result['recovery_missing_dimensions']=[name for name in core.get('missing_dimensions',[]) if name not in recovered]
    result['recovery_basis']='fragment anchors plus bounded explicit journal references; content retrieved only by choice'
    result['automatic_resumption']=False
    return result


def compare_recorded_development(previous,current):
    """Compare discrete record identities/revisions; revision is development, not loss."""
    dimensions={}
    for name,page in current.get('dimensions',{}).items():
        prior=previous.get('dimensions',{}).get(name)
        old={r['id']:r for r in (prior or {}).get('records',[])}
        now={r['id']:r for r in page['records']}
        retained=0;revised=0;new=0;unseen=0
        for identifier,row in now.items():
            if identifier in old:
                retained+=1
                if row!=old[identifier]:revised+=1
            else:new+=1
        for identifier in old:
            if identifier not in now:unseen+=1
        dimensions[name]={'state':'compared' if prior else 'baseline',
            'retained_records':retained,'revised_records':revised,'new_records':new,
            'previous_records_not_observed':unseen,'current_page_complete':page['complete'],
            'missing_is_loss':False,'behavioral_continuity':'not_assessed',
            'measurement':'explicit chosen journal metadata; retained revisions can change normally'}
    return {'schema':'ina.recorded_development_comparison/V1','status':current.get('status','unavailable'),
            'dimensions':dimensions,'changes_are_not_failures':True,'global_score_adjusted':False}


def recovery_inventory(memory_root):
    """Fixed optional journal artifact for the existing explicit capsule workflow.

    No scan, backup, restore, automatic scheduling or access to thought storage.
    Includes all chosen goal/task/decision/tendency revisions in the one database.
    """
    from prospective_memory import intention_path
    path=intention_path(memory_root)
    if not path.exists():return {'status':'unavailable','artifacts':[],'automatic_backup':False}
    if path.is_symlink():raise ValueError('journal recovery source must not be a symbolic link')
    return {'status':'available','artifacts':[{'source':str(path),'logical_path':'memory/continuity/intentions/intentions.sqlite3','kind':'sqlite'}],
            'automatic_backup':False,'scope':'chosen journal only; not a complete developmental backup'}
