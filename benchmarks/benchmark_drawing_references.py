"""Voluntary source display, scoped reads and bounded catalogue navigation."""
import os,tempfile,json,ast,typing
from pathlib import Path
BASELINE='8592c90ce5f46c1180975477250223af7eef2bc2'


def assess(version):
    if os.environ.get('INA_OFFLINE_REFERENCE_MEMORY_TESTS')!='1':return {'correct':0,'total':0,'cases':[],'status':'blocked'}
    from PIL import Image
    import drawing_reference as dr
    from ina_desktop import files as current
    if version=='V1':
        from historical_source import historical_module,historical_text
        f=historical_module('ina_desktop/files.py',BASELINE);paint=historical_text('paint_window.py',BASELINE)
    else:f=current;paint=Path('paint_window.py').read_text()
    rows=[]
    def add(name,ok,component):rows.append({'case':name,'correct':bool(ok),'component':component})
    available='def _api_reference_set(' in paint
    explorer=historical_text('ina_file_explorer.py',BASELINE) if version=='V1' else Path('ina_file_explorer.py').read_text()
    add('explorer labels an incomplete directory view','partial listing' in explorer and 'list_bounded(' in explorer,'visible_navigation')
    add('own drawing API can choose a bounded reference set',available,'availability')
    add('own drawing API can clear references without stopping drawing','elif action == "reference_clear"' in paint,'choice')
    with tempfile.TemporaryDirectory(prefix='reference_compare_') as tmp:
        root=Path(tmp);folder=root/'music';folder.mkdir();path=folder/'cover.png';Image.new('RGB',(1200,900),'green').save(path);original=path.read_bytes()
        fs=f.VirtualFileSystem((f.VirtualDrive('music','music',folder),))
        if available:
            refs=dr.load_references(fs,[{'drive':'music','path':'cover.png'}]);safe=path.read_bytes()==original
            add('selected original bytes remain unchanged',safe,'provenance')
            add('selected image thumbnail respects display pixel budget',refs[0]['image'].width<=360 and refs[0]['image'].height<=270,'resources')
            add('unlabelled cover remains filename-only',refs[0]['label_source']=='filename only; content not inferred','uncertainty')
            denied=False
            try:dr.load_references(fs,[{'drive':'music','path':'cover.png'}]*5)
            except ValueError:denied=True
            add('fifth reference is rejected',denied,'resources')
            options=dr.reference_options(fs);add('choosing references does not auto-train or auto-select',not options['automatic_training'] and not options['automatic_selection'],'choice')
        else:
            for name,component in [('selected original bytes remain unchanged','provenance'),('selected image thumbnail respects display pixel budget','resources'),('unlabelled cover remains filename-only','uncertainty'),('fifth reference is rejected','resources'),('choosing references does not auto-train or auto-select','choice')]:add(name,False,component)
        for i in range(100): (folder/f'item{i}.txt').write_text('fixture')
        bounded=hasattr(fs,'list_bounded')
        if bounded:
            page=fs.list_bounded('music',limit=16);bounded=page['inspected']==16 and not page['complete']
        add('directory discovery admits only the requested prefix',bounded,'navigation')
        images=next((d for d in f.configured_drives({},'Fixture',project_root=root) if d.id=='images'),None)
        add('public image collection has a read-only virtual drive',images is not None and images.writable is False,'reachability')
    return {'correct':sum(r['correct'] for r in rows),'total':len(rows),'cases':rows,'baseline_revision':BASELINE if version=='V1' else None,
            'scope':'synthetic source display contracts; absent V1 affordances are unassessed, not poor artistic ability; separate real Tk check required'}
