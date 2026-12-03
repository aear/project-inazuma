"""Synthetic fixture boundaries; execute real source functions without runtime startup."""
import ast,re,typing
from pathlib import Path
BASELINE='8592c90ce5f46c1180975477250223af7eef2bc2'

def source(path,version):
    if version=='V1':
        from historical_source import historical_text
        return historical_text(path,BASELINE)
    return Path(path).read_text()

def functions(path,names,version='V2',env=None):
    tree=ast.parse(source(path,version))
    nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in names]
    assert set(n.name for n in nodes)==set(names)
    scope={'__name__':'synthetic_fidelity', 're':re,'Path':Path,**vars(typing),**(env or {})}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),path,'exec'),scope)
    return scope

def render_fixture(version,text,gloss,mode='english',indexes=None):
    symbols=['sym_'+str(i) for i,_ in enumerate(gloss.split())]
    captured={}
    def encode(*args,**kwargs):
        captured.update(kwargs.get('context') or {})
        result={'symbols':symbols,'unknown':[]}
        if indexes is not None:result['symbol_source_indexes']=indexes
        return result
    def dual(*args,**kwargs):
        return {'native_text':' '.join('λ'+str(i) for i in range(len(symbols))),
                'native_tokens':['λ'+str(i) for i in range(len(symbols))],
                'gloss_tokens':gloss.split(), 'native_sources':dict.fromkeys(symbols,'fixture'),
                'gloss_sources':dict.fromkeys(symbols,'fixture')}
    select=functions('language_processing.py',['select_symbolic_message_text'],version)['select_symbolic_message_text']
    env=functions('discord_bridge.py',['_encode_selected_text_expression','_extract_tokens','_is_emotion_or_sound_symbol'],version,
        {'generate_symbolic_reply_from_text':encode,'build_dual_symbolic_message':dual,'select_symbolic_message_text':select})
    rendered,metadata=env['_encode_selected_text_expression'](text,child='Fixture',language_preference=mode,max_symbols=24)
    return rendered,metadata,captured


def queue_fixture(version):
    from types import SimpleNamespace
    tree=ast.parse(source('paint_window.py',version))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='PaintWindow')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_process_api_queue')
    queue=[{'id':str(i)} for i in range(12)];store={'queue':queue};clock=[0.]
    def process(command):clock[0]+=.030;return command
    env={'time':SimpleNamespace(monotonic=lambda:clock[0]),'PAINT_API_QUEUE_KEY':'queue',
        'PAINT_API_LAST_RESULT_KEY':'result','PAINT_API_MAX_COMMANDS_PER_TICK':12,
        'PAINT_API_QUEUE_BUDGET_SECONDS':.025,'get_inastate':lambda key:store.get(key),
        'update_inastate':lambda key,value:store.__setitem__(key,value),'_utc_now':lambda:'fixture'}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'paint_queue_fixture','exec'),env)
    env['_process_api_queue'](SimpleNamespace(_process_api_command=process,_publish_api_status=lambda *a,**k:None))
    return store,queue


def symbol_fixture(version):
    import sys
    from types import SimpleNamespace
    from unittest.mock import patch
    calls=[]
    env={'load_output_guidance':lambda *a,**k:{},'_load_text_vocab_links_scoped':lambda *a,**k:{'links':[]},
         '_build_text_vocab_word_symbol_index':lambda *a,**k:{'calm':'calm'},'resolve_text_vocab_meanings':lambda *a,**k:[],
         '_shadow_audit_text_vocab_mappings':lambda *a,**k:None,'guess_language_code':lambda *a:'en',
         '_memory_root':lambda *a:Path('/tmp/fixture'),'load_symbol_to_token':lambda *a,**k:{'gnu':{'word':'gnu','embedding':[1.],'language':'en'}},
         '_ensure_vocab_embeddings':lambda *a,**k:calls.append('embedding_update') or True,
         'save_symbol_to_token':lambda *a,**k:calls.append('save'), 'seed_self_question':lambda *a,**k:calls.append('seed'),
         '_EMBEDDER':SimpleNamespace(embed_text=lambda *a,**k:calls.append('nearest') or [1.],cosine=lambda *a:1.),
         'adaptive_symbol_limit':lambda *a,**k:24,'speak_symbolically':lambda *a,**k:None,'_words_from_value':lambda *a:[],
         'build_dual_symbolic_message':lambda *a,**k:{'text':'fixture'},'_build_reply_transformer_insights':lambda *a:{},'text_length_profile':lambda *a:{}}
    f=functions('language_processing.py',['generate_symbolic_reply_from_text'],version,env)['generate_symbolic_reply_from_text']
    with patch.dict(sys.modules,{'symbol_vocab_store':SimpleNamespace(load_symbol_subset=lambda *a,**k:None)}):
        out=f('calm ask calm',child='Fixture',playback=False,context={'require_exact_word_mapping':True,'preserve_token_occurrences':True})
    return out,calls
