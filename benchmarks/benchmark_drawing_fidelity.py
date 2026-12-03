"""Real Pillow pixels and independent analytic/geometry checks; no personal artwork."""
import os,math
from benchmarks.creative_fidelity_fixtures import BASELINE,functions

def assess(version):
    if os.environ.get('INA_OFFLINE_CREATIVE_LANGUAGE_TESTS')!='1':return {'correct':0,'total':0,'cases':[],'status':'blocked'}
    from PIL import Image,ImageDraw
    import numpy as np
    import paint_fidelity as pf
    rows=[]
    def add(name,ok,component):rows.append({'case':name,'correct':bool(ok),'component':component})
    # Compile the pinned original raster method, retaining its actual Pillow call.
    if version=='V1':
        import ast,types
        from benchmarks.creative_fidelity_fixtures import source
        cls=next(n for n in ast.parse(source('paint_window.py','V1')).body if isinstance(n,ast.ClassDef) and n.name=='PaintWindow')
        node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_draw_segment')
        env={'tk':types.SimpleNamespace(ROUND='round')};exec(compile(ast.Module(body=[node],type_ignores=[]),'pinned_paint','exec'),env)
        def draw(im,points,width,color):
            canvas=types.SimpleNamespace(create_line=lambda *a,**k:None)
            window=types.SimpleNamespace(image=im,draw=ImageDraw.Draw(im),canvas=canvas,dirty=False)
            for a,b in zip(points,points[1:]):env['_draw_segment'](window,*a,*b,color=color,width=width,image_color=color)
    else:
        def draw(im,points,width,color):pf.paint_stroke(im,points,width=width,color=color)
    im=Image.new('RGBA',(128,96),(0,0,0,0));draw(im,[(25,25),(95,65)],10,(255,80,0,255))
    alpha=np.array(im)[:,:,3]
    add('subpixel edge coverage exists',np.any((alpha>0)&(alpha<255)),'edge_quality')
    add('round end cap extends beyond endpoint',im.getpixel((22,23))[3]>180,'cap_geometry')
    yy,xx=np.mgrid[:96,:128];dx,dy=70,40
    t=np.clip(((xx+.5-25)*dx+(yy+.5-25)*dy)/(dx*dx+dy*dy),0,1)
    dist=np.hypot(xx+.5-(25+t*dx),yy+.5-(25+t*dy))
    ideal=np.clip(5.5-dist,0,1)*255
    mae=float(np.mean(np.abs(alpha.astype(float)-ideal)))
    challenger=Image.new('RGBA',(128,96),(0,0,0,0))
    pf.paint_stroke(challenger,[(25,25),(95,65)],width=10,color=(255,80,0,255),samples=4)
    challenger_mae=float(np.mean(np.abs(np.array(challenger)[:,:,3].astype(float)-ideal)))
    add('analytic stroke coverage mean error below 1.4 alpha units',mae<1.4,'independent_quality')
    transparent=Image.new('RGBA',(128,96),(0,0,0,0));draw(transparent,[(20,40),(100,40)],12,(220,10,10,128))
    add('translucent pigment retains alpha',transparent.getpixel((60,40))[3]==128,'alpha')
    draw(transparent,[(20,40),(100,40)],12,(0,0,0,0))
    eraser=np.array(transparent)[:,:,3]
    add('transparent brush erases covered centre',transparent.getpixel((60,40))[3]==0,'eraser')
    add('eraser retains partial edge coverage',np.any((eraser>0)&(eraser<128)),'eraser')
    add('distant pixels stay unchanged',im.getpixel((0,95))==(0,0,0,0),'locality')
    if version=='V2':
        curve=pf.flatten_cubic([(5,45),(10,0),(90,0),(95,45)])
        add('curve has original endpoints and controlled shape',curve[0]==(5,45) and curve[-1]==(95,45) and min(p[1] for p in curve)<15 and len(curve)<=257,'curve')
        back=pf.flatten_cubic([(0,0),(100,0),(-100,0),(1,0)])
        add('collinear reversing curve is not discarded',max(p[0] for p in back)>20 and min(p[0] for p in back)<-20,'curve')
        unchanged=im.tobytes();safe=True
        for points,width,samples in [([(float('nan'),1)],4,2),([(1,1)],float('inf'),2),([(1,1)]*4097,1,2),([(1,1)],1,5)]:
            try:pf.paint_stroke(im,points,width=width,color='red',samples=samples);safe=False
            except ValueError:pass
        add('invalid work is rejected without image mutation',safe and im.tobytes()==unchanged,'resources')
    else:
        for name,component in [('curve has original endpoints and controlled shape','curve'),('collinear reversing curve is not discarded','curve'),('invalid work is rejected without image mutation','resources')]:add(name,False,component)
    from benchmarks.creative_fidelity_fixtures import queue_fixture
    queued,original=queue_fixture(version)
    add('expensive commands yield after a complete mark',queued['result']['processed']==1,'responsiveness')
    add('yield preserves every pending command in order',queued['result']['results']+queued['queue']==original,'compatibility')
    return {'correct':sum(r['correct'] for r in rows),'total':len(rows),'cases':rows,'baseline_revision':BASELINE if version=='V1' else None,
            'measurements':{'analytic_alpha_mae':mae,'stronger_4x_candidate_alpha_mae':challenger_mae},'scope':'synthetic raster/curve fidelity only; no artistic skill, intent or live responsiveness claim'}
