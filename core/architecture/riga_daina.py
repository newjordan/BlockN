"""Daina: imagined Riga song festival theatre. Metres, Y up, stage faces -Z."""
import numpy as np
from .kigumi import block
from .woolhall import cut_stock


def shoe(travel=0):
    """Fixed fork and tusk; the oak tongue travels longitudinally inside the cheeks."""
    if abs(travel) > .24:
        raise ValueError('tusk strikes slot end')
    ys = [0,.36,.71,.95,1.3]
    yield 'fork',cut_stock([-.84,-.32,.32,.84],ys,[-1,-.12,.12,1],
                           lambda i,j,k: not ((i==1 and j) or (j==2 and k==1)))
    tongue = cut_stock([-.32,.32],[*ys[1:3],.95,1.48],[-1.6,-.36,.36,1.6],
                       lambda i,j,k: j!=1 or k!=1)
    yield 'slider',tongue.apply_translation((0,0,travel))
    yield 'tusk',block(-1.08,1.08,.71,.95,-.12,.12)


def level(x):
    return 24-.004*x*x


def soffit(z):
    return 4*np.clip((-z-2)/16,0,1)-8*np.clip((z-2)/16,0,1)


def tree(x):
    h = level(x)
    yield 'pad',block(x-1.3,x+1.3,1,1.5,-1.3,1.3)
    yield 'oak',block(x-.8,x+.8,1.5,h-2.48,-.88,.88)
    for role,m in shoe():
        yield role,m.apply_translation((x,h-2.48,0))
    for z in range(-18,18,2):
        chord = block(x-.44,x+.44,h-1,h,z,z+2)
        chord.vertices[:,1] += soffit(chord.vertices[:,2])
        yield 'chord',chord
    for side in (-1,1):
        for d in (6,12,16):
            start = 5+(16-d)*.65
            end = h-1+soffit(side*d)
            arm = block(x-.3,x+.3,start,end,-.4,.4)
            arm.vertices[:,2] += side*(.88+(d-.88)*(arm.vertices[:,1]-start)/(end-start))
            top = arm.vertices[:,1]==end
            arm.vertices[top,1] += soffit(arm.vertices[top,2])-soffit(side*d)
            yield 'arm',arm


def shell(a):
    # Shared polygonal spring lines: each bay rises into a shell trumpet.
    xs = np.linspace(a,a+10,21)
    heights = np.linspace(level(a),level(a+10),21)+3.6*np.sin(np.linspace(0,np.pi,21))
    def panel(i,z,w,y,t):
        m = block(xs[i],xs[i+1],y,y+t,z,z+w)
        x,v,u = m.vertices.T
        v += np.interp(x,xs,heights)+soffit(u)
        return m
    for i in range(20):
        for z in range(-18,19,2):
            yield 'arch',panel(i,z-.14,.28,0,.45)
        for j in range(144):
            yield ('pine' if (i+j//8)%3 else 'honey'),panel(i,-18+j/4,.25,.45,.12)
        for k in range(6):
            yield ('wine' if k!=2 else 'ivory'),panel(i,-18.24,.1,-.63+k*.2,.2)


def terraces():
    # Four fan sectors with stepped aisles between; radial depth one metre.
    for j in range(32):
        r = 25+j
        y = .3*j
        for i in range(-48,48):
            def arc(lo,hi,b,t):
                m = block(i,i+1,b,t,lo,hi)
                x,_,z = m.vertices.copy().T
                m.vertices[:,0] = -z*np.sin(x/48)
                m.vertices[:,2] = -z*np.cos(x/48)
                return m
            yield 'riser',arc(r,r+1,-.1,y)
            if i%24 in (0,23):
                yield 'step',arc(r+.5,r+1,y,y+.15)
            else:
                yield 'foot',arc(r+.56,r+.72,y,y+.38)
                yield 'bench',arc(r+.43,r+.85,y+.38,y+.46)
                yield 'back',arc(r+.85,r+.93,y+.38,y+.83)


def members():
    yield 'green',block(-46,46,-.32,-.1,-58,21)
    yield 'stage',block(-41,41,-.1,.84,-13,19)
    for j in range(128):
        for x in range(-40,40,5):
            yield 'board',block(x,x+5,.84,1,-13+j/4,-12.75+j/4)
    for x in range(-40,41,10):
        yield from tree(x)
        if x<40:
            yield from shell(x)
            for j in range(12):
                yield 'choir',block(x,x+10,1,1.34+.34*j,4+j,5+j)
            for j in range(40):
                u = x+j/4
                yield 'pipe',block(u,u+.21,1,level(u)-9+2*np.sin(j*np.pi/40),17,17.4)
    for j in range(6):
        yield 'step',block(-14,14,-.1,1-j*.18,-13.4-j*.4,-13-j*.4)
    yield from terraces()
