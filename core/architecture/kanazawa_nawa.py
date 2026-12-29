"""Kanazawa Nawa. Speculative winter palace; ideal point fairleads, Y up, m."""
from math import sin, cos, tau
import numpy as np
from .chichibu import roundwood
from .garan import gallery, place
from .kanazawa_tsuri import pine, pole
from .ukai import hall
from .woolhall import cut_stock, block

ISLES = [(x,-21+abs(x)*.25) for x in range(-32,33,16)]+[(s*x,z) for x,z in [(32,5),(16,1)] for s in (-1,1)]


def collar():
    """U halves clasp a square mast; two through bars, four vertical cotters."""
    zs = [-.72,-.55,-.51,-.43,-.39,-.2,.2,.39,.43,.51,.55,.72]
    ys = [18.5,18.78,18.94,19.22]
    for s in (-1,1):
        jaw = cut_stock([0,.2,.72],ys,zs,lambda i,j,k:
                        not (i==0 and k==5 or j==1 and k in (1,2,3,7,8,9)))
        yield 'jaw',jaw.apply_scale([s,1,1])
    xs = [-1,-.82,-.72,.72,.82,1]
    for z in (-.47,.47):
        grid = [z+d for d in (-.08,-.04,.04,.08)]
        yield 'bar',cut_stock(xs,ys[1:3],grid,lambda i,j,k:k!=1 or i not in (1,3))
        for i in (1,3):
            yield 'cotter',cut_stock(xs[i:i+2],[18.6,*ys[1:3],19.15],grid[1:3],lambda *a:True)
    yield 'crown',roundwood(1.4,.18,0,19.22,0,.32)


def lines():
    for x,z in ISLES:
        for i in range(36):
            a = tau*i/36
            eye = np.array([x+1.4*sin(a),19.31,z+1.4*cos(a)])
            tip = np.array([x+6*sin(a),5,z+6*cos(a)])
            yield eye,tip


def rigging():
    for eye,tip in lines():
        yield 'guide',pole(eye,eye+[0,.16,0],.115)
        yield 'stay',pole(eye,tip,.048)
        yield 'tail',pole(eye,eye-[0,1,0],.048)


def members():
    yield 'ice',block(-48,48,-3,0,-38,42)
    for x,z in ISLES:
        yield 'ishi',roundwood(7.4,1,x,-.48,z)
        yield 'snow',roundwood(7.2,.17,x,.52,z)
        yield from place(pine(),x,z)
        shoulder = cut_stock([-.34,-.2,.2,.34],[18.2,18.5],[-.34,-.2,.2,.34],lambda i,j,k:i!=1 or k!=1)
        yield "shoulder",shoulder.apply_translation([x,0,z])
        yield from place(collar(),x,z)
    for x in (-28,0,28):
        yield from place(hall(6 if not x else 3),x,29)
        for i in range(-2,3):
            for j in range(-3,4):
                a,b = x+3*i,29+2*j
                yield 'mat',block(a-1.4,a+1.4,2,2.05,b-.91,b+.91)
                yield 'silk',block(a-.5,a+.5,2.05,2.18,b-.45,b+.45)
        for i in range(10):
            yield 'tread',block(x-2,x+2,.2*i,.2*i+.2,16+i*.4,16.4+i*.4)
    for turn,x,z in [(0,0,-32),(1,40,-8),(3,-40,-8),(2,0,16)]:
        # Straight promenade decks with covered galleries, open entries at stairs.
        n = 36 if not x else 24
        yield 'bank',block(x-(n if not x else 3),x+(n if not x else 3),-.6,0,z-(n if x else 3),z+(n if x else 3))
        spans = [(-24,-4),(4,24)] if turn==2 else [(-n,n)]
        for lo,hi in spans:
            yield from place(gallery(lo,hi),x,z,turn)
    for s in (-1,1):
        for z in (-32,16):
            for i in range(18):
                a,b = sorted((s*(35+i*.4),s*(35.4+i*.4)))
                yield "board",block(a,b,-.23,0,z-2,z+2)
    yield from rigging()
