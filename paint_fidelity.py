"""Bounded subpixel stroke rasterization and optional cubic drawing controls.

No file access, learning, topic selection, or publishing. Input paths are retained
by the existing paint mark/creative lineage mechanisms.
"""
from __future__ import annotations

import math
from PIL import Image, ImageDraw, ImageColor, ImageChops

MAX_POINTS = 4096
MAX_PIXELS = 900*600
MAX_MASK_PIXELS = 9*1024*1024


def _points(points):
    if type(points) not in (list, tuple) or not 1 <= len(points) <= MAX_POINTS:
        raise ValueError('stroke point budget')
    result = []
    for p in points:
        if type(p) not in (list, tuple) or len(p) != 2:
            raise ValueError('stroke needs coordinate pairs')
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in p):
            raise ValueError('stroke needs finite coordinates')
        result.append((float(p[0]), float(p[1])))
    return result


def paint_stroke(image, points, *, width, color, samples=2):
    """Round caps/joins and antialiased coverage on a local bounded mask.

    A transparent brush is the existing paint eraser: remove destination alpha
    proportionally to coverage instead of painting an opaque background colour.
    """
    if image.mode != 'RGBA' or image.width*image.height > MAX_PIXELS:
        raise ValueError('RGBA canvas pixel budget')
    if type(width) not in (int, float) or not math.isfinite(width) or not 1 <= width <= 72:
        raise ValueError('stroke width must be finite and 1..72')
    if type(samples) is not int or not 1 <= samples <= 4:
        raise ValueError('stroke sample budget')
    points = _points(points)
    # Clip before calculating a tile; huge finite coordinates cannot allocate.
    points = [(max(0., min(image.width, x)), max(0., min(image.height, y))) for x,y in points]
    radius = width/2
    left = max(0, math.floor(min(p[0] for p in points)-radius-2))
    top = max(0, math.floor(min(p[1] for p in points)-radius-2))
    right = min(image.width, math.ceil(max(p[0] for p in points)+radius+2))
    bottom = min(image.height, math.ceil(max(p[1] for p in points)+radius+2))
    if left >= right or top >= bottom: return
    size = (right-left, bottom-top)
    if size[0]*size[1]*samples*samples > MAX_MASK_PIXELS:
        raise ValueError('stroke coverage mask budget')
    rgba = ImageColor.getcolor(color, 'RGBA') if isinstance(color, str) else tuple(color)
    if len(rgba)==3:rgba=(*rgba,255)
    if len(rgba)!=4 or any(type(v) is not int or not 0<=v<=255 for v in rgba):
        raise ValueError('stroke requires RGBA colour')
    mask = Image.new('L', (size[0]*samples,size[1]*samples), 0)
    draw = ImageDraw.Draw(mask)
    coords = [((x-left)*samples,(y-top)*samples) for x,y in points]
    diameter = max(1, round(width*samples))
    if len(coords)>1:draw.line(coords,fill=255,width=diameter,joint='curve')
    r=width*samples/2
    for x,y in coords:
        draw.ellipse((x-r,y-r,x+r,y+r),fill=255)
    if samples>1:mask=mask.resize(size,Image.Resampling.LANCZOS)
    old=image.crop((left,top,right,bottom))
    if rgba[3]==0:
        alpha=ImageChops.multiply(old.getchannel('A'),ImageChops.invert(mask))
        old.putalpha(alpha);result=old
    else:
        if rgba[3]!=255:mask=mask.point([round(v*rgba[3]/255) for v in range(256)])
        source=Image.new('RGBA',size,rgba);source.putalpha(mask)
        result=Image.alpha_composite(old,source)
    image.paste(result,(left,top))


def flatten_cubic(control_points, *, tolerance=.5, max_points=257):
    """Adaptive de Casteljau subdivision; no generated drawing subject or goal."""
    points = _points(control_points)
    if len(points)!=4:raise ValueError('cubic path needs four control points')
    if type(tolerance) not in (int,float) or not math.isfinite(tolerance) or not .05<=tolerance<=4:
        raise ValueError('curve tolerance budget')
    if type(max_points) is not int or not 2<=max_points<=257:
        raise ValueError('curve point budget')
    result=[points[0]]
    def midpoint(a,b):return ((a[0]+b[0])/2,(a[1]+b[1])/2)
    stack=[(points,0)]
    while stack:
        (a,b,c,d),depth=stack.pop()
        dx,dy=d[0]-a[0],d[1]-a[1];length=math.hypot(dx,dy)
        # A collapsed chord is not necessarily a flat/empty curve.
        flat=(max(math.dist(a,b),math.dist(a,c)) if length<1e-12 else
              max(abs(dy*(b[0]-a[0])-dx*(b[1]-a[1])),abs(dy*(c[0]-a[0])-dx*(c[1]-a[1])))/length)
        polygon_length=math.dist(a,b)+math.dist(b,c)+math.dist(c,d)
        flat=max(flat,(polygon_length-length)/2)
        if flat<=tolerance:
            if len(result)+len(stack)+1>max_points:raise ValueError('curve exceeds point budget')
            result.append(d);continue
        if depth>=12 or len(result)+len(stack)+2>max_points:
            raise ValueError('curve exceeds subdivision budget')
        ab,bc,cd=midpoint(a,b),midpoint(b,c),midpoint(c,d)
        abc,bcd=midpoint(ab,bc),midpoint(bc,cd);middle=midpoint(abc,bcd)
        stack.extend([((middle,bcd,cd,d),depth+1),((a,ab,abc,middle),depth+1)])
    return result
