"""Gokayama-inspired silk manor. Five drying lofts under a 2:1 thatch roof."""
import trimesh
from .kigumi import block, wedged_bent


BENTS = range(-21,22,3)
SIDES = (-1,1)


def turns(x,y,z):
    """Closed hemp bands. Each edge follows the rake on both blade faces."""
    for dx in (-.06,0,.06):
        vertices, faces = [], []
        for u in (dx-.025,dx+.025):
            h = y-2*u*(1 if x>0 else -1)
            for t in (0,.042):
                for a,b in ((-1,-1),(1,-1),(1,1),(-1,1)):
                    vertices.append((x+u,h+a*(.4+t),z+.08+b*(.26+t)))
        for i in range(4):
            j = (i+1)%4
            for a,b,c,d in ((i,j,j+8,i+8),(i+4,i+12,j+12,j+4),
                            (i,i+4,j+4,j),(i+8,j+8,j+12,i+12)):
                faces.extend(((a,b,c),(a,c,d)))
        m = trimesh.Trimesh(vertices,faces,process=False)
        if m.volume<0:
            m.invert()
        yield 'hemp',m


def rake(s,a,b,h,t,z0,z1):
    m = block(*sorted((s*a,s*b)),h,h+t,z0,z1)
    m.vertices[:,1] += 24-2*abs(m.vertices[:,0])
    return m


def frame(z):
    yield from wedged_bent(10,z,.4,3.55)
    yield 'summer',block(-10.4,10.4,3.55,4,z-.21,z+.21)
    for s in SIDES:
        x = 10*s
        yield 'ishi',block(x-.48,x+.48,0,.4,z-.48,z+.48)
        shoe = block(*sorted((s*9.6,x)),4,4.1,z-.18,z+.18)
        top = shoe.vertices[:,1]>4
        shoe.vertices[top,1] = 24.1-2*abs(shoe.vertices[top,0])
        yield 'heel',shoe
        yield 'blade',rake(s,0,10,.1,.8,z-.18,z+.18)
    for k in range(1,5):
        r,y = 10-1.6*k,4.5+3.2*k
        yield 'collar',block(-r-.35,r+.35,y-.2,y+.2,z+.18,z+.34)
        for s in SIDES:
            yield from turns(s*r,y,z)


def nursery(x,y,z):
    # Slatted trays hang from two consecutive collars, not the floor below.
    for a in (x-.65,x+.65):
        for b in (z+.26,z+3.26):
            yield 'cord',block(a-.03,a+.03,y-2.65,y-.2,b-.03,b+.03)
            for tier in range(4):
                h = y-2.65+tier*.52
                yield 'knot',block(a-.115,a+.115,h-.09,h,b-.07,b+.07)
    for tier in range(4):
        h = y-2.65+tier*.52
        for a in (x-.58,x+.58):
            yield 'rail',block(a-.04,a+.04,h,h+.09,z+.18,z+3.34)
        for j in range(19):
            b = z+.3+j*.15
            yield 'bamboo',block(x-.62,x+.62,h+.09,h+.13,b,b+.105)
        for a in (x-.61,x+.61):
            yield 'rim',block(a-.01,a+.01,h+.13,h+.21,z+.26,z+3.26)


def lofts():
    base = 0
    for k in range(5):
        y = 4.7+3.2*k if k else 4
        n = 47-8*k
        for j in range(-n,n):
            spans = [(-21.5,.6),(2.6,21.5)] if 4<=j<10 else [(-21.5,21.5)]
            for a,b in spans:
                yield 'board',block(.2*j,.2*(j+1),y,y+.11,a,b)
        for x in (1,1.8):
            yield 'ladder',block(x-.05,x+.05,base,y+.11,.6,.71)
        for i in range(1,round((y+.11-base)/.3)):
            h = base+i*.3
            yield 'tread',block(1.05,1.75,h,h+.06,.61,.7)
        base = y+.11
        if k:
            for z in list(BENTS)[:-1:2]:
                for s in SIDES:
                    yield from nursery(s*(8.9-1.6*k),y-.2,z)


def envelope():
    for s in SIDES:
        for i in range(14):
            for j in range(13):
                z = -20.8+3*i+.2*j
                yield 'siding',block(10*s-.08,10*s+.08,.4,3.55,z,z+.2)
        for j in range(22):
            yield 'batten',rake(s,j*.5,j*.5+.13,.9,.23,-22.5,22.5)
        for j in range(55):
            for i in range(75):
                z = -22.5+i*.6
                yield ('rush','reed','straw')[(i*7+j*j+i*j)%3],rake(
                    s,j*.2,j*.2+.2,1.13,1.37 if not j else 1.23+.03*((j+3*i)%5),z,z+.6)
        z = s*21.65
        for j in range(-50,50):
            x = j*.2
            top = 24.9-2*max(abs(x),abs(x+.2))
            for y,end in zip((0,4,7.9,11.1,14.3,17.5),(4,7.9,11.1,14.3,17.5,25)):
                if y>=top or (not y and -6<=j<6):
                    continue
                b = min(end,top)
                if b>y+2.4 and j%16 not in (0,1,14,15):
                    yield 'panel',block(x,x+.2,y,y+.65,z-.15,z+.15)
                    yield 'renji',block(x,x+.06,y+.65,y+2.3,z-.09,z+.09)
                    y += 2.3
                yield 'panel',block(x,x+.2,y,b,z-.15,z+.15)
    for s in SIDES:
        saddle = rake(s,0,.2,2.5,.38,-22.5,22.5)
        top = saddle.vertices[:,1]+2*abs(saddle.vertices[:,0])>26.6
        saddle.vertices[top,1] = 26.88
        yield 'crest',saddle


def members():
    yield 'earth',block(-14,14,-.4,0,-25,25)
    for z in BENTS:
        yield from frame(z)
    yield from lofts()
    yield from envelope()
