"""Synthetic primitives only; never loads Ina's world, body or experience."""
import os
BASELINE='8592c90ce5f46c1180975477250223af7eef2bc2'


def assess(version):
    if os.environ.get('INA_OFFLINE_CREATIVE_LANGUAGE_TESTS')!='1':
        return {'correct':0,'total':0,'cases':[],'status':'blocked','baseline_revision':BASELINE if version=='V1' else None}
    import numpy as np
    from historical_source import historical_module
    import geometry_utils
    m=historical_module('geometry_utils.py',BASELINE) if version=='V1' else geometry_utils
    rows=[]
    def add(name,ok,component):rows.append({'case':name,'correct':bool(ok),'component':component})
    def stats(mesh):
        v=mesh.vertexes();f=mesh.faces();tri=v[f]
        normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        dots=np.einsum('ij,ij->i',normals,tri.mean(axis=1))
        return v,f,dots
    cube=m.get_unit_cube_meshdata();cv,cf,cd=stats(cube)
    sphere=m.get_unit_sphere_meshdata();sv,sf,sd=stats(sphere)
    cyl=m.get_unit_cylinder_meshdata();yv,yf,yd=stats(cyl)
    add('cube surfaces face outward',np.all(cd>0),'normals')
    add('sphere surfaces face outward',np.all(sd>0),'normals')
    add('cylinder surfaces face outward',np.all(yd>0),'normals')
    add('default triangle budgets are preserved',len(cf)==12 and len(sf)==352 and len(yf)==64,'resources')
    add('sphere stays within its physical radius',np.allclose(np.linalg.norm(sv,axis=1),.5),'geometry')
    add('primitive bounds are unchanged',np.allclose(cv.min(axis=0),[-.5]*3) and np.allclose(cv.max(axis=0),[.5]*3) and np.allclose(yv[:,2].min(),-.5),'geometry')
    more=m.get_unit_sphere_meshdata(32,24);higher=m.get_unit_cylinder_meshdata(32)
    add('sphere detail request is honored after a legacy request',len(more.faces())==1472,'cache')
    add('cylinder detail request is honored after a legacy request',len(higher.faces())==128,'cache')
    add('same detail reuses the same cached object',m.get_unit_sphere_meshdata(32,24) is more,'cache')
    add('request order does not change later default detail',len(m.get_unit_sphere_meshdata().faces())==352,'compatibility')
    def oriented_edges(mesh):
        from collections import Counter
        edges=Counter((int(a),int(b)) for f in mesh.faces() for a,b in zip(f,(*f[1:],f[0])))
        return all(n==1 and edges[(b,a)]==1 for (a,b),n in edges.items())
    add('sphere edge orientation is a closed consistent surface',oriented_edges(sphere),'topology')
    add('cube edge orientation is a closed consistent surface',oriented_edges(cube),'topology')
    if version=='V2':
        bounded=True
        for args in ((65,12),(16,49),(True,12),(16,float('nan'))):
            try:m.get_unit_sphere_meshdata(*args);bounded=False
            except ValueError:pass
        profile=m.world_mesh_profile('balanced');legacy=m.world_mesh_profile()
        choice=profile['sphere']=={'segments':32,'rings':24} and legacy['sphere']=={'segments':16,'rings':12}
        try:m.world_mesh_profile('unbounded');choice=False
        except ValueError:pass
    else:bounded=choice=False
    add('detail rejects invalid and oversized budgets',bounded,'resources')
    add('extra detail is an explicit bounded option',choice,'choice')
    return {'correct':sum(r['correct'] for r in rows),'total':len(rows),'cases':rows,
            'baseline_revision':BASELINE if version=='V1' else None,
            'scope':'primitive geometry and allocation/selection contracts; no real-world enjoyment, collision change or production GPU/frame-rate claim'}
