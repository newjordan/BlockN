"""Dalarna raising green. Five imagined dance barns, wave of fifteen rigid trees.
Metres, Y up. External lowering tackle omitted.
"""
import numpy as np
from .chichibu import roundwood
from .woolhall import cut_stock, brace
from .kigumi import block, solid, _U, _V, _W


def heel():
    """Two shells trap a square arbor and receive a shouldered birch stem.
    Slide two continuous hourglass keys parallel to the arbor before mounting.
    """
    x = [-.65,-.24,.24,.65]
    y = [-1,-.71,-.53,-.32,.32,.53,.71,.86,1.24]
    z = [-.58,-.32,-.23,0,.23,.32,.58]

    def flare(m):
        _,v,w = m.vertices.T
        for c in (-.62,.62):
            edge = np.isclose(abs(v-c),.09)&np.isclose(abs(w),.23)
            v[edge] = c+np.sign(v[edge]-c)*.155
        return m

    for side,name in enumerate(('back','front')):
        def timber(i,j,k):
            if j==3 and 1<=k<=4:
                return False
            if k in (2,3) and (j in (1,5) or (j==7 and i==1)):
                return False
            return k//3==side
        yield name,flare(cut_stock(x,y,z,timber))
    for c in (-.62,.62):
        yield 'bow',flare(cut_stock([-.79,.79],[c-.09,c+.09],z[2:5],lambda *_: True))
    yield 'tenon',block(-.24,.24,.86,1.24,-.23,.23)


def spindle(r,beg,end,bore=0):
    m = roundwood(r,end-beg,0,beg,0,bore)
    m.vertices[:] = m.vertices[:,[1,0,2]]*[1,-1,1]
    return m


def tree(h):
    yield 'arbor',block(-.84,.84,-.32,.32,-.32,.32)
    yield from heel()
    yield 'birch',block(-.33,.33,1.24,h,-.33,.33)
    for s in (-1,1):
        yield 'journal',spindle(.296,*sorted((s*.84,s*1.86)))
        yield 'yard',block(*sorted((s*.33,s*4.8)),h-5,h-4.62,-.2,.2)
        a = s*3.1
        yield 'strap',block(a-.08,a+.08,h-6,h-5,-.07,.07)
        for j in range(48):
            t = (j+_U)*np.pi/24
            r = 1.34+.32*_V
            yield 'flower' if j%4==0 else 'leaf',solid(np.column_stack((a+r*np.sin(t),h-7.66+r*np.cos(t),.34*_W-.17)))
    for j in range(120):
        t = (j+_U)*np.pi/6
        r = .43+.14*_V
        yield 'gold' if j%6==0 else 'leaf',solid(np.column_stack((r*np.sin(t),1.48+(h-7)*(j+_U)/120+.24*(1-_W),r*np.cos(t))))
    yield 'gold',roundwood(.54,.74,0,h,0)
    for s in (-1,1):
        yield 'eye',spindle(.61,*sorted((s*1,s*1.7)),.30)
        x = s*1.35
        arc = .61*np.sin(np.linspace(-np.pi/2,np.pi/2,25))
        fork = cut_stock([x-.35,x+.35],[-3,0],arc,lambda *_: True)
        _,v,w = fork.vertices.T
        top = v==0
        v[top] = -np.sqrt(np.maximum(0,.61**2-w[top]**2))
        yield 'fork',fork
        yield 'foot',block(x-.53,x+.53,-3.4,-3,-2,2)


def hall(h):
    for j in range(144):
        yield 'board',block(-16,16,-.28,0,j/4,j/4+.248)
    for z in range(0,37,3):
        yield 'tie',block(-18,18,h-.64,h,z-.26,z+.26)
        yield 'king',block(-.24,.24,h,h+15,z-.24,z+.24)
        for s in (-1,1):
            for x in (9*s,15*s):
                yield 'mast',block(x-.32,x+.32,0,h-.64,z-.32,z+.32)
                for d in ((-s,) if abs(x)==15 else (-1,1)):
                    yield 'knee',brace(x,h-4,z,d*2.64,3.36)
            yield 'queen',block(9*s-.22,9*s+.22,h,h+10,z-.22,z+.22)
            yield 'strut',brace(0,h,z,9*s,10)
            for a,y,rise in [(18,h,10),(9,h+10,5)]:
                yield 'rafter',solid(np.column_stack((s*(a-9*_U),y+rise*_U-.46*_V,z+s*(.3*_W-.15))))
    for s in (-1,1):
        for x,y in [(15,h-.64),(9,h+10)]:
            yield 'plate',block(s*x-.22,s*x+.22,y-.36,y,-1,37)
        for j in range(120):
            z = .3*j
            yield 'pale',block(s*15-.08,s*15+.08,0,1.45,z,z+.13)
        yield 'rail',block(15*s-.18,15*s+.18,1.45,1.66,0,36)
        for row in range(28):
            t = row+_U
            y = h+10*t/14 if row<14 else h+10+5*(t-14)/14
            for j in range(64):
                motif = abs(j%16-8)+abs(row%14-7)
                role = 'cream' if motif==6 else 'red' if motif<6 else 'slate'
                yield role,solid(np.column_stack((s*(18-9*t/14),y+.16*_V,18+s*.61*(32-j-_W))))
    yield 'ridge',block(-.24,.24,h+15,h+15.54,-2,38)


def members():
    yield 'green',block(-101,101,-1,-.4,-55,58)
    for j in range(-2,3):
        x,z = j*40,12-10*abs(j)
        h = 20-4*abs(j)
        yield 'ishi',block(x-16,x+16,-.6,-.28,z-.4,z+36.4)
        for role,m in hall(h):
            yield role,m.apply_translation([x,0,z])
        for a in (-10,0,10):
            for role,m in tree(h+19-abs(a)):
                yield role,m.apply_translation([x+a,3,z-6])
