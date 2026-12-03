"""Offline synthetic rendering regressions; never inspect learned/private state."""
import os
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from unittest import SkipTest
if os.environ.get('INA_OFFLINE_CREATIVE_LANGUAGE_TESTS')!='1':
    raise SkipTest('source-only creative/language checks require verified shutdown')
from benchmarks.creative_fidelity_fixtures import functions,render_fixture


def test_current_drawing_geometry_and_delivery_contracts():
    from benchmarks import benchmark_drawing_fidelity as drawing, benchmark_world_geometry_fidelity as geometry, benchmark_conversation_delivery_fidelity as delivery
    for module in (drawing,geometry,delivery):
        result=module.assess('V2')
        assert result['total']>0
        assert not [r for r in result['cases'] if not r['correct']],result


def test_selected_symbol_alignment_preserves_occurrences_and_never_uses_nearest_guess():
    import sys
    calls=[]
    def no_write(*args,**kwargs):raise AssertionError('selected rendering must not update or save embeddings or seed self-questions')
    class Embedder:
        def embed_text(self,*args,**kwargs):calls.append('nearest');return [1.]
        def cosine(self,*args):return 1.
    env={
        'load_output_guidance':lambda *a,**k:{},'_load_text_vocab_links_scoped':lambda *a,**k:{'links':[]},
        '_build_text_vocab_word_symbol_index':lambda *a,**k:{'calm':'calm'},
        'resolve_text_vocab_meanings':lambda *a,**k:[], '_shadow_audit_text_vocab_mappings':lambda *a,**k:None,
        'guess_language_code':lambda *a:'en','_memory_root':lambda *a:Path('/tmp/fixture'),
        'load_symbol_to_token':lambda *a,**k:{'gnu':{'word':'gnu','embedding':[1.],'language':'en'}},
        '_ensure_vocab_embeddings':no_write,'save_symbol_to_token':no_write,'seed_self_question':no_write,
        '_EMBEDDER':Embedder(),'adaptive_symbol_limit':lambda *a,**k:24,
        'speak_symbolically':lambda *a,**k:None,'_words_from_value':lambda *a:[],
        'build_dual_symbolic_message':lambda *a,**k:{'text':'fixture'},
        '_build_reply_transformer_insights':lambda *a:{},'text_length_profile':lambda *a:{},
    }
    scope=functions('language_processing.py',['generate_symbolic_reply_from_text'],env=env)
    # A known explicit link must repeat, a missing middle word must not shift its neighbour.
    with patch.dict(sys.modules,{'symbol_vocab_store':SimpleNamespace(load_symbol_subset=lambda *a,**k:None)}):
        out=scope['generate_symbolic_reply_from_text']('calm ask calm',child='Fixture',playback=False,
            context={'require_exact_word_mapping':True,'preserve_token_occurrences':True})
    assert out['symbols']==['calm','calm']
    assert out['symbol_source_indexes']==[0,2]
    assert out['unknown']==['ask']
    assert calls==[]


def test_selected_renderer_keeps_english_and_literal_mapping_distinct():
    text='could you ask one short what'
    out,meta,ctx=render_fixture('V2',text,'could you gnu one short got',indexes=list(range(6)))
    assert 'English expression: '+text in out
    assert meta['literal_gloss_role']=='retained_mapping_not_preference_or_intent'
    assert meta['native_meaning_certified'] is False
    assert meta['native_translation_complete'] is False
    assert meta['native_translation_scope']=='lexical_correspondence_not_semantic_fidelity'


def test_skip_alignment_cannot_reassign_unknown_token_as_pronoun():
    out,meta,_=render_fixture('V2','ask you','you',indexes=[1])
    assert meta['selected_expression_source_indexes']==[1]
    assert meta['native_translation_complete'] is False
    assert 'incomplete_source_token_alignment' in meta['native_translation_rejections']


def test_repeated_word_translation_has_occurrence_coverage():
    out,meta,_=render_fixture('V2','calm calm','calm calm',indexes=[0,1])
    assert meta['native_translation_complete'] is True
    out,meta,_=render_fixture('V2','calm calm','calm',indexes=[0])
    assert meta['native_translation_complete'] is False


def test_cubic_error_against_independent_polynomial_samples():
    from paint_fidelity import flatten_cubic
    controls=[(10,80),(25,-20),(90,110),(115,10)]
    line=flatten_cubic(controls,tolerance=.25)
    def distance(p,a,b):
        dx,dy=b[0]-a[0],b[1]-a[1];norm=dx*dx+dy*dy
        t=max(0,min(1,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/norm)) if norm else 0
        return math.hypot(p[0]-a[0]-t*dx,p[1]-a[1]-t*dy)
    for i in range(1001):
        t=i/1000;u=1-t
        p=tuple(u*u*u*controls[0][j]+3*u*u*t*controls[1][j]+3*u*t*t*controls[2][j]+t*t*t*controls[3][j] for j in (0,1))
        assert min(distance(p,a,b) for a,b in zip(line,line[1:]))<=.25


def test_raster_source_over_and_eraser_preserve_existing_pigment():
    from PIL import Image
    from paint_fidelity import paint_stroke
    im=Image.new('RGBA',(64,64),(0,0,255,255))
    paint_stroke(im,[(10,32),(54,32)],width=10,color=(255,0,0,128))
    assert im.getpixel((32,32))==(128,0,127,255)
    before=im.getpixel((32,32))
    paint_stroke(im,[(10,32),(54,32)],width=10,color=(0,0,0,0))
    assert im.getpixel((32,32))==(*before[:3],0)
    assert im.getpixel((0,0))==(0,0,255,255)


def test_curve_resource_and_invalid_colour_are_atomic():
    from PIL import Image
    from paint_fidelity import paint_stroke,flatten_cubic
    im=Image.new('RGBA',(64,64),(1,2,3,4));before=im.tobytes()
    with pytest.raises(ValueError):paint_stroke(im,[(1,1)],width=4,color=(1,2,300))
    assert im.tobytes()==before
    with pytest.raises(ValueError):flatten_cubic([(0,0),(0,100),(100,0),(100,100)],max_points=2)
    with pytest.raises(ValueError):flatten_cubic([(0,0)]*4,tolerance=float('nan'))


def test_mesh_caches_are_bounded_and_centred():
    import geometry_utils as g
    import numpy as np
    for n in range(3,12):
        sphere=g.get_unit_sphere_meshdata(n,12)
        cylinder=g.get_unit_cylinder_meshdata(n)
        assert np.all(np.abs(sphere.vertexes())<=.500001)
        assert np.all(np.abs(cylinder.vertexes())<=.500001)
    assert g._sphere_meshdata.cache_info().currsize<=4
    assert g._cylinder_meshdata.cache_info().currsize<=4
    assert g.world_mesh_profile()['sphere']=={'segments':16,'rings':12}
    # A caller cannot mutate a returned profile and change future defaults.
    p=g.world_mesh_profile();p['sphere']['rings']=999
    assert g.world_mesh_profile()['sphere']['rings']==12


def test_queue_deadline_keeps_pending_command_identity_and_order():
    from benchmarks.creative_fidelity_fixtures import queue_fixture
    store,original=queue_fixture('V2')
    assert store['result']['processed']==1
    assert store['queue']==original[1:]
    assert store['queue'][0] is original[1]


def test_real_scene_flattens_transport_and_preserves_repair_exhaustion():
    from conversation_scene import ConversationSceneBuffer
    from conversation_repair import offer_question_repair
    from benchmarks.benchmark_conversation_grounding import message
    b=ConversationSceneBuffer()
    for i in range(2):
        b.observe(message('u'+str(i),'What is fun?'))
        own=message('a'+str(i),'English expression: Could you ask one short who, what, or where question?\nNative: λ\nWord-for-word: could you gnu one short got\nEmotion/sound signal: sym_emotion_36742',speaker='Ina',is_self=True)
        b.observe(own)
    q=message('next','What is fun?');scene=b.observe(q)
    assert '\n' not in scene['turns'][-2]['text']
    result=offer_question_repair(q.text,scene,reason='unsupported_question_structure')
    assert result['candidate_text'] is None and result['basis']=='repair_opportunity_exhausted'


def test_replayed_backend_ids_do_not_consume_multiple_opportunities():
    from conversation_scene import ConversationSceneBuffer
    from conversation_repair import _recent_own_repairs
    from benchmarks.benchmark_conversation_grounding import message
    b=ConversationSceneBuffer()
    u=message('first','What is fun?');b.observe(u)
    a=message('reply','English expression: Could you rephrase that question?\nNative: λ',speaker='Ina',is_self=True);b.observe(a)
    q=message('next','Why is that?')
    b.ingest_context(q,[{'message_id':'backend-first','author_id':'mira','author_name':'Mira','content':'What is fun?','is_self':False},
                        {'message_id':'backend-reply','author_id':'ina','author_name':'Ina','content':a.text,'is_self':True}])
    scene=b.observe(q)
    assert len(_recent_own_repairs(scene))==1
