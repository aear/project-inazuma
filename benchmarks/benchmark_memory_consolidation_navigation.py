"""Separate index-read contracts from voluntary navigation and synthetic packing."""
import os,json,tempfile,sqlite3,ast,typing
from pathlib import Path
BASELINE='8592c90ce5f46c1180975477250223af7eef2bc2'


def store_scope(root,version,calls):
    if version=='V1':
        from historical_source import historical_text
        source=historical_text('memory_graph.py',BASELINE)
    else:source=Path('memory_graph.py').read_text()
    tree=ast.parse(source);nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='_MemoryIndexStore' or isinstance(n,ast.FunctionDef) and n.name=='_load_memory_index']
    from types import SimpleNamespace
    env={**vars(typing),'Path':Path,'sqlite3':sqlite3,
         'json':SimpleNamespace(load=lambda f:calls.append('json_load') or json.load(f),loads=json.loads),
         '_safe_float':lambda v,default=0:float(v or default),'_memory_index_db_path':lambda child:root/'AI_Children'/child/'memory/memory_map.sqlite',
         '_persist_memory_index_db':lambda *a,**k:calls.append('rebuild')}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'pinned_or_current_store','exec'),env)
    return env


def assess(version):
    if os.environ.get('INA_OFFLINE_REFERENCE_MEMORY_TESTS')!='1':return {'correct':0,'total':0,'cases':[],'status':'blocked'}
    from memory_index import ensure_memory_index_db
    import memory_maintenance_tools as tools
    if version=='V1':
        from historical_source import historical_text
        catalog=historical_text('personal_tool_runtime.py',BASELINE)
    else:catalog=Path('personal_tool_runtime.py').read_text()
    rows=[]
    def add(name,ok,component):rows.append({'case':name,'correct':bool(ok),'component':component})
    with tempfile.TemporaryDirectory(prefix='consolidation_compare_') as tmp:
        root=Path(tmp);source=root/'AI_Children/Fixture/memory/memory_map.json';source.parent.mkdir(parents=True)
        source.write_text(json.dumps({f'f{i:04}':{'tier':'short','filename':f'frag_{i}.json','tags':['art'],'size_bytes':100} for i in range(257)}))
        db=source.with_suffix('.sqlite');ensure_memory_index_db(source,db)
        calls=[];env=store_scope(root,version,calls);cwd=Path.cwd();os.chdir(root)
        try:
            store=env['_MemoryIndexStore']('Fixture')
            add('schema 3 is accepted without reading/rebuilding whole JSON',not calls and store.conn is not None,'current_schema')
            add('lookup availability does not eagerly count the catalogue',store._count is None and bool(store),'bounded_start')
            denied=False
            try:store.conn.execute("UPDATE fragments SET tier='changed' WHERE frag_id='f0000'")
            except sqlite3.OperationalError:denied=True
            add('cognitive index connection is read-only',denied,'source_preservation')
            store.close()
            source.write_text(source.read_text()+' ');calls.clear()
            store=env['_MemoryIndexStore']('Fixture');add('stale catalogue defers instead of reconstructing during cognition',store.conn is None and not calls,'stale')
            store.close();db.unlink();calls.clear();result=env['_load_memory_index']('Fixture')
            add('missing catalogue does not fall back to raw JSON',not calls and result=={} and not db.exists(),'missing')
            if hasattr(result,'close'):result.close()
        finally:os.chdir(cwd)
        # Restore a current independent fixture for page/trial checks.
        ensure_memory_index_db(source,db)
        available='"memory_consolidation_review"' in catalog
        add('voluntary metadata review tool is available',available,'reachability')
        if available:
            ids=[];cursor=None;valid=True
            while True:
                page=tools.review_consolidation_page('Fixture',root,{},cursor=cursor,limit=32)
                if page['status']!='reviewed':valid=False;break
                ids.extend(row['frag_id'] for row in page['rows']);cursor=page['cursor']
                if page['complete']:break
            add('keyset continuation admits each selected metadata row once',valid and ids==[f'f{i:04}' for i in range(257)],'resume')
            add('review preserves raw traces and never claims semantic equivalence',not page['moves_memory'] and not page['payloads_read'] and all(not g['semantic_equivalence_certified'] for g in page['co_location_hints']),'provenance')
            trial=tools.trial_lossless_pack(root/'personal')
            add('synthetic packing preserves every byte and origin reference',trial['metrics']['traces_verified']==128 and not trial['originals_retired'],'lossless_trial')
            add('packing trial cannot silently cut over live readers',not trial['live_cutover_available'] and not trial['live_memory_accessed'],'choice')
        else:
            for name,component in [('keyset continuation admits each selected metadata row once','resume'),('review preserves raw traces and never claims semantic equivalence','provenance'),('synthetic packing preserves every byte and origin reference','lossless_trial'),('packing trial cannot silently cut over live readers','choice')]:add(name,False,component)
    if version=='V1':
        from historical_source import historical_module
        authority=historical_module('instruction_authority.py',BASELINE)
    else:import instruction_authority as authority
    denied=True
    for action in ('memory_consolidation_review','memory_pack_trial','image_reference_options'):
        try:authority.seal_code_command({'action':action,'source':'discord'},authority.LOCAL_VOLUNTARY_CODE_AUTHORITY);denied=False
        except authority.InstructionAuthorityError:pass
    add('new choices require voluntary authority and reject external instructions',denied,'authority')
    return {'correct':sum(r['correct'] for r in rows),'total':len(rows),'cases':rows,'baseline_revision':BASELINE if version=='V1' else None,
            'scope':'synthetic metadata navigation, index compatibility and byte preservation; not 150-million-file throughput, semantic consolidation or live migration'}
