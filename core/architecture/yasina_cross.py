"""Yasina: imagined Hutsul five-crib church. Metres, Y up."""
import numpy as np
from .kigumi import block
from .woolhall import cut_stock
from .petajavesi_crib import turn, wedge, T


def hooks(r):
    """Opposed stop hooks drop together vertically before driving a radial key."""
    z = [-r*T,-1,-.56,-.16,.16,.56,1,r*T]
    h = [5,4,1,2,4,1,0]
    for i,role in enumerate(('lower','upper')):
        m = cut_stock([r-.48,r+.48],[0,.24,.36,.6,.72,.96],z,
                      lambda a,b,c: (b>=h[c])==i and not (c==3 and b==2))
        x,y,w = m.vertices.T
        end = abs(w)>1
        w[end] = np.sign(w[end])*T*x[end]
        yield role,m
    yield 'lock',block(r-.48,r+.48,.36,.6,-.16,.16)


def skirt(r,q,y,h,rows):
    for j in range(rows):
        a,b = r+(q-r)*j/rows,r+(q-r)*(j+1)/rows
        count = max(2,round(a*2.7))
        for i in range(count):
            m = wedge(b,a,0,.13,2*i/count-1,2*(i+1)/count-1)
            x,t,_ = m.vertices.T
            t += y+h*(r-x)/(r-q)
            yield ('copper' if j in (0,rows-2) else 'shale' if (i+j)%4 else 'ash'),m


def face(tall):
    # Each mitre bears directly on a mast. Corbel inwards under each apron.
    yield 'mast',block(8,8.96,.8,12,T*8.5-.48,T*8.5+.48)

    y = 12
    for i,r in enumerate((8.5,6.5,4.5)):
        for role,m in hooks(r):
            yield role,m.apply_translation([0,y,0])
        y += .96
        for j in range(5):
            yield 'log',wedge(r-.48-.4*(j+1),r+.48-.4*(j+1),y+j*.48,.48)
        yield from skirt(8.98 if not i else r+1.45,r-1.52,y,2.4,9)
        y += 2.4
        n = 15 if tall else 6
        for j in range(n):
            if 1<=j<n-1:
                for s in (-1,1):
                    m = wedge(r-2.48,r-1.52,y,.4,*sorted((0,s)))
                    m.vertices[m.vertices[:,2]==0,2] = .46*s
                    yield 'pine',m
            else:
                yield 'log',wedge(r-2.48,r-1.52,y,.4)
            y += .4
        yield 'gold',block(r-2.1,r-1.9,y-.4*(n-1),y-.4,-.06,.06)
    yield 'cap',wedge(.05,3.4,y,.4)
    yield from skirt(3.4,.12,y+.4,11 if tall else 7,28)


def wall(door,south):
    yield 'foot',block(9,9.6,0,.8,-9,9)
    for j in range(28):
        y = .8+.4*j
        gap = 1.9 if door and j<12 else 0
        for s in (-1,1):
            a = gap
            if 9<=j<21:
                yield 'log',block(9,9.6,y,y+.4,*sorted((s*a,s*4)))
                a = 6
            yield 'pine' if j%2 else 'log',block(9,9.6,y,y+.4,*sorted((s*a,s*9)))
    for s in (-1,1):
        for k in range(-1,2):
            z = s*5+.5*k
            yield 'gold',block(9.2,9.4,4.4,9.2,z-.05,z+.05)
        for y in (5.95,7.55):
            yield 'gold',block(9.4,9.5,y,y+.1,s*5-1,s*5+1)
        if door:
            yield 'post',block(9,9.6,0,12,*sorted((s*9,s*9.6)))
        elif s>0 and south:
            yield 'post',block(9,9.6,0,12,9,9.6)


def cell(tall):
    yield 'ishi',block(-9,9,0,.6,-9,9)
    for i in range(72):
        yield 'board',block(-9,9,.6,.8,i/4-9,i/4-8.75)
    for n in range(8):
        yield from turn(face(tall),n)
        if n%2:
            for s in (-1,1):
                m = block(8.98,13,12,12.35,*sorted((0,s)))
                x,_,z = m.vertices.T
                outer = x>10
                x[outer] = np.where(z[outer]==0,9*np.sqrt(2),9)
                z *= T*x
                yield "copper",next(turn([("corner",m)],n))[1]
    top = 12+3*(.96+2.4+(6 if tall else 2.4))+.4+(11 if tall else 7)
    yield 'cross',block(-.12,.12,top-.2,top+2.7,-.12,.12)
    for h,w in ((1.5,1.1),(2.2,.55)):
        for s in (-1,1):
            yield 'cross',block(*sorted((s*.12,s*w)),top+h,top+h+.15,-.1,.1)
    if not tall:
        for n in (0,2,6):
            yield from turn(wall(n==0,n==2),n)
        for s in (-1,1):
            for i in range(8):
                x = -6+i*1.6
                yield 'bench',block(x,x+.55,1.2,1.36,*sorted((s*2,s*6)))
                for p in (2.3,5.7):
                    yield 'leg',block(x,x+.55,.8,1.2,s*p-.12,s*p+.12)


def members():
    yield from cell(True)
    for n in range(0,8,2):
        yield from turn(((role,m.apply_translation([18,0,0])) for role,m in cell(False)),n)
