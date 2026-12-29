"""Lofoten Børs — imagined stepped stockfish exchange. Metres, Y up."""
from .woolhall import block, brace, cut_stock
from .lofoten_hjell import catch
from .garan import slope


def scarf(draft=.05):
    """Double stop on a four-metre ridge course; vertical tapered oak key."""
    if not .02 <= draft <= .1:
        raise ValueError('key draft')
    xs = [-.28,-.09,.09,.28]
    ys = [-.32,-.14,0,.14,.32]
    zs = [-2,-.8,-.52,-.3,-.11,.11,.3,.52,.8,2]
    depths = [4,1,3,2,2,2,1,3,0]

    def taper(m):
        x,y,z = m.vertices.T
        inner = abs(z)<.2
        z[inner] *= 1+draft*y[inner]/.11
        return m

    for lower,role in enumerate(('cap','heel')):
        m = cut_stock(xs,ys,zs,lambda i,j,k: (j<depths[k])==bool(lower)
                      and not (i==1 and k==4))
        yield role,taper(m)
    yield 'key',taper(cut_stock(xs[1:3],[-.46,*ys,.5],zs[4:6],lambda *_:True))


def rack():
    for z in range(-32,-3,4):
        for s in (-1,1):
            yield 'leg',brace(s*4,0,z,-s*3.86,9)
        if z==-4:
            break
        for role,m in scarf():
            yield role,m.apply_translation((0,9.32,z+2))
        for j in range(4):
            y = 1.9+j*2
            for s in (-1,1):
                x = s*(4-3.86*y/9+.25)
                yield 'spar',block(x-.14,x+.14,y-.12,y+.12,z,z+4)
                for k in range(7):
                    yield from catch(x,y,z+.5+k*.5)


def exchange(n):
    h = n*4
    for z in range(0,25,4):
        for x in (-5,5):
            yield 'mast',block(x-.26,x+.26,0,h,z-.26,z+.26)
        yield 'truss',block(-5.5,5.5,h,h+.48,z-.22,z+.22)
        yield 'king',block(-.18,.18,h+.48,h+6,z-.18,z+.18)
        for s in (-1,1):
            yield 'leg',brace(s*4,h+.48,z,-s*3.72,4.35)
            a,b = sorted((0,6*s))
            yield slope('pine',a,b,z-.19,z+.19,lambda x,z:h+6-abs(x)*1.1,.28)
        for level in range(n):
            y = level*4
            if level:
                yield 'tie',block(-4.74,4.74,y-.58,y-.2,z-.2,z+.2)
                for s in (-1,1):
                    yield 'leg',brace(s*4.63,y-2.3,z,-s*1.9,1.72)
            if z==24:
                continue
            if level:
                for j in range(16):
                    a = z+j*.25
                    yield 'floor',block(-4.74,4.74,y-.2,y,a,a+.25)
            for s in (-1,1):
                x = s*5
                for j in range(12):
                    a = z+.26+j*.29
                    yield 'red',block(x-.08,x+.08,y,y+4,a,a+.29)
                yield 'trim',block(x-.34,x+.34,y+3.73,y+4,z,z+4)
    for z in (-.34,24.34):
        for i in range(-20,20):
            x = i*.25
            yield 'red',block(x,x+.25,h,h+6-1.1*max(abs(x),abs(x+.25)),z-.08,z+.08)
            if abs(x+.125)>1.5:
                yield 'ochre' if n==7 else 'red',block(x,x+.25,0,h,z-.08,z+.08)
        for level in range(n):
            y = level*4
            yield 'trim',block(-5.4,5.4,y+3.65,y+4,z-.15,z+.15)
            for s in (-1,1):
                x = s*1.58
                yield 'trim',block(x-.08,x+.08,y,y+3.65,z-.14,z+.14)
                x = s*3.25
                for j in range(3):
                    for k in range(4):
                        a,b = x-.65+j*.45,y+1+k*.46
                        yield 'light',block(a,a+.39,b,b+.4,z-.12,z+.12)
                for b in (y+.85,y+2.84):
                    yield 'trim',block(x-.8,x+.8,b,b+.14,z-.16,z+.16)
            if level:
                yield 'rail',block(-1.5,1.5,y+1,y+1.12,z-.09,z+.09)
                for j in range(11):
                    x = (j-5)*.26
                    yield 'pine',block(x-.04,x+.04,y,y+1,z-.05,z+.05)
    for s in (-1,1):
        for i in range(24):
            a,b = sorted((s*i/4,s*(i+1)/4))
            yield slope("batten",a,b,-1.5,25.5,lambda x,z:h+6.28-1.1*abs(x),.09)
            for j in range(54):
                c = -1.5+j*.5
                yield slope('snow' if j%3 else 'frost',a,b,c,c+.5,lambda x,z:h+6.37-1.1*abs(x),.2)


def members():
    yield 'sea',block(-72,72,-4,-2,-40,35)
    for i in range(-4,5):
        x = i*14
        for stream in (rack(),exchange(7-abs(i))):
            for role,m in stream:
                yield role,m.apply_translation((x,0,0))
        for j in range(-132,112):
            a = j*.25
            yield 'deck',block(x-7,x+7,-.2,0,a,a+.25)
        for u in (x-5,x,x+5):
            yield 'pine',block(u-.34,u+.34,-.72,-.2,-33,28)
            for z in range(-32,29,4):
                yield 'pile',block(u-.29,u+.29,-4,-.72,z-.29,z+.29)
