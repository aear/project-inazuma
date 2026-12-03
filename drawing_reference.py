"""Optional read-only visual references; never train, trace, draw or publish."""
from __future__ import annotations
import io
import json
import warnings
from pathlib import Path
from PIL import Image,ImageOps
from ina_desktop.files import VirtualFileSystem,configured_drives

IMAGE_SUFFIXES={'.png','.jpg','.jpeg','.webp'}
MAX_REFERENCES=4
MAX_SOURCE_PIXELS=25_000_000
THUMBNAIL_SIZE=(360,270)


def reference_filesystem(config,child,*,project_root=None):
    project_root = Path(project_root) if project_root is not None else Path(__file__).resolve().parent
    fs=VirtualFileSystem(configured_drives(config,child,project_root=project_root))
    allowed={'music','images','ina_hdd'}
    fs.drives={k:v for k,v in fs.drives.items() if k in allowed}
    return fs


def _catalogue(fs,drive,directory):
    catalogue={}
    if drive=='images':
        try:
            raw=fs.read('images',str(Path(directory)/'collection.json'),max_bytes=256*1024)
            data=json.loads(raw)
            source_items=data.get('items') if isinstance(data,dict) else None
            if isinstance(source_items,list) and len(source_items)<=64:
                for item in source_items:
                    if isinstance(item,dict) and isinstance(item.get('file'),str) and Path(item['file']).name==item['file']:
                        fields={k:str(item.get(k) or '')[:512] for k in ('title','artistDisplayName','objectDate','medium','culture','objectName','objectURL','rights','labels_source','source_api')}
                        fields['source']='museum catalogue; not exhaustive visual ground truth'
                        catalogue[item['file']]=fields
        except (OSError,ValueError,PermissionError,RecursionError):pass
    return catalogue


def reference_options(fs,drive='music',directory='',*,limit=64):
    if type(limit) is not int or not 1<=limit<=128:raise ValueError('reference listing budget 1..128')
    page=fs.list_bounded(drive,directory,limit=limit)
    catalogue=_catalogue(fs,drive,directory)
    entries=[]
    for row in page['entries']:
        if row['directory'] or Path(row['name']).suffix.lower() in IMAGE_SUFFIXES:
            entries.append({**row,'path':str(Path(directory)/row['name']),**({'catalogue_metadata':catalogue[row['name']]} if row['name'] in catalogue else {})})
    return {'schema':'ina.drawing_reference_options/V1','drives':fs.describe(),'drive':drive,
            'directory':directory,'entries':entries,'complete':page['complete'],
            'scope':'one bounded directory prefix; no recursive search or inferred image labels',
            'choices':['choose_one_or_more','browse_directory','clear','defer','decline'],
            'max_references':MAX_REFERENCES,'automatic_training':False,'automatic_selection':False}


def load_references(fs,items):
    """Validate all selected images before the display changes; originals stay read-only."""
    if type(items) is not list or not 1<=len(items)<=MAX_REFERENCES:
        raise ValueError('choose 1..4 image references')
    prepared=[]
    catalogues={}
    for item in items:
        if type(item) is not dict or set(item)-{'drive','path'}:raise ValueError('reference needs drive and relative path')
        drive=item.get('drive');relative=item.get('path')
        if type(drive) is not str or type(relative) is not str or len(relative)>2048:raise ValueError('invalid reference')
        if Path(relative).suffix.lower() not in IMAGE_SUFFIXES:raise ValueError('PNG, JPEG or WebP image required')
        raw=fs.read(drive,relative)
        with warnings.catch_warnings():
            warnings.simplefilter('error',Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(raw)) as source:
                if source.format not in {'PNG','JPEG','WEBP'} or source.width*source.height>MAX_SOURCE_PIXELS:
                    raise ValueError('reference image pixel/format budget')
                size=source.size
                # Decode only a single still; EXIF orientation is presentation, not a label.
                source.seek(0)
                if source.format=='JPEG':source.draft('RGB',THUMBNAIL_SIZE)
                thumb=ImageOps.exif_transpose(source).convert('RGB')
                thumb.thumbnail(THUMBNAIL_SIZE,Image.Resampling.LANCZOS)
                key=(drive,str(Path(relative).parent))
                if key not in catalogues:catalogues[key]=_catalogue(fs,*key)
                metadata=catalogues[key].get(Path(relative).name)
                prepared.append({'drive':drive,'path':relative,'source_size':list(size),
                                 **({'catalogue_metadata':metadata} if metadata else {}),
                                 'label':Path(relative).name,'label_source':'filename only; content not inferred',
                                 'image':thumb.copy()})
    return prepared


def public_reference_rows(prepared):
    return [{k:v for k,v in row.items() if k!='image'} for row in prepared]
