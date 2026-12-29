"""Kiso Seki — speculative river relay between eight cliff watch towers. Metres, Y up."""
from .akita import rod
from .chichibu import roundwood
from .garan import place
from .kigumi import wedged_bent
from .nagahama import roof
from .woolhall import block, cut_stock


STATIONS = (-42,-14,14,42)


def drum():
    """Chamfered capstan: three staggered through slots, lower sweep pinned twice."""
    grid = [-1,-.62,-.38,-.22,.22,.38,.62,1]
    xs = sorted(grid+[-.52,-.44,.44,.52])
    ys = [.32,.56,.78,.9,1.12,1.6,2.04,2.38,2.82,3.1]
    def keep(i,j,k):
        x = (xs[i]+xs[i+1])/2
        z = (grid[k]+grid[k+1])/2
        return not (1<=j<=3 and abs(z)<.38 or j==5 and abs(z)<.22 or
                    j==7 and abs(x)<.22 or j==2 and .44<abs(x)<.52)
    body = cut_stock(xs,ys,grid,keep)
    for v in body.vertices:
        if abs(v[0])==abs(v[2])==1:
            v[[0,2]] *= .85
    yield 'drum',body
    yield 'boom',cut_stock([-1.3,-.52,-.44,.44,.52,10.93],ys[1:5],[-.38,.38],
                           lambda i,j,k: j!=1 or i%2==0)
    for x in (-.48,.48):
        yield 'pin',block(x-.04,x+.04,.78,.9,-1.16,1.16)
    yield 'lever',block(-2.65,2.65,1.6,2.04,-.22,.22)
    yield 'cross',block(-.22,.22,2.38,2.82,-2.65,2.65)


def swing():
    yield from drum()
    yield 'pivot',roundwood(.45,1,0,-.68,0)
    for i in range(4,11):
        yield 'red',block(i-.08,i+.08,1.12,1.96,-.08,.08)
        yield 'paper',roundwood(.19,.45,i,1.96,0)
    yield 'gold',block(3.8,10.4,2.41,2.5,-.1,.1)


def raft():
    for i in range(-7,8):
        x = .5*i
        yield 'log',rod((x,.12,-5),(x,.12,5),.25)
    for z in (-4,-2,0,2,4):
        yield 'lash',block(-3.8,3.8,.37,.55,z-.13,z+.13)
    for i in range(-10,10):
        yield 'deck',block(i*.32,i*.32+.32,.55,.68,-4.4,4.4)
    yield 'mast',block(-.09,.09,.68,6,-.09,.09)
    yield 'red',block(.09,2.5,4,6,-.04,.04)
    yield 'gold',rod((1.3,5,-.07),(1.3,5,.07),.7)


def tower():
    for level in range(3):
        w = 6-level
        base = 7+level*7
        for j in range(-4,5):
            z = j*w/4
            yield from wedged_bent(w,z,base,base+5)
            yield 'beam',block(-w-1,w+1,base+5,base+5.4,z-.15,z+.15)
            if abs(j)<4:
                for s in (-1,1):
                    yield "cord",block(w*s-.03,w*s+.03,base+4.17,base+5.4,z+w/8-.03,z+w/8+.03)
                    yield 'paper',roundwood(.27,.95,w*s,base+3.22,z+w/8)
        for s in (-1,1):
            yield 'plate',block(s*w-.24,s*w+.24,base+5.4,base+5.72,-w-1,w+1)
            for i in range(-30,31):
                x = i*w/30
                yield 'red',block(x-.045,x+.045,base,base+1.3,s*(w+.5)-.05,s*(w+.5)+.05)
            yield 'gold',block(-w-.2,w+.2,base+1.3,base+1.45,s*(w+.5)-.1,s*(w+.5)+.1)
        if level==2:
            for j in range(-4,5):
                for x in range(-4,5):
                    h = base+5.72+5*(1-abs(x)/7)**1.55+.6*(j/5)**8
                    yield 'strut',block(x-.1,x+.1,base+(5.72 if abs(x)==4 else 5.4),h,j*1.4-.1,j*1.4+.1)
            yield from roof(7,7,base+6,5,18,28)
        else:
            for i in range(40):
                yield 'deck',block(-w,w,base+6.72,base+7,(i-20)*w/20,(i-19)*w/20)
            for x in range(-w+1,w):
                yield 'joist',block(x-.13,x+.13,base+5.4,base+6.72,-w,w)
            for turn in range(4):
                for i in range(36):
                    for j in range(4):
                        m = block(i,i+1,base+5.72,base+5.86,j,j+1)
                        x,y,z = m.vertices.T
                        z[:] = w+3-z*.75
                        x[:] = (x/18-1)*z
                        y += (w+3-z)/3+.38*(x/z)**8
                        m.invert()
                        yield from place([("kawara",m)],0,0,turn)


def gallery():
    for i in range(-30,31):
        z = 2*i
        for x in (-6,0,6):
            yield 'pile',block(x-.28,x+.28,-2,6,z-.28,z+.28)
            if i<30:
                yield 'brace',rod((x,.4,z),(x,6,z+2),.13)
        yield 'beam',block(-7,7,6,6.65,z-.26,z+.26)
    for i in range(-20,20):
        yield 'deck',block(.35*i,.35*(i+1),6.65,7,-61,61)
    for z in STATIONS:
        yield from place(tower(),0,z)


def members():
    yield 'water',block(-32,32,-2,0,-80,80)
    for s in (-1,1):
        for i in range(-17,18):
            yield 'cliff',block(27,32,-2,11+(i*i+3*i)%13,4*i-2,4*i+2).apply_translation([29.5*(s-1),0,0])
        yield from place(gallery(),20*s,0)
    for z in STATIONS:
        for s in (-1,1):
            yield 'socket',roundwood(1.4,1,11*s,-.68,z,.46)
            yield 'foot',roundwood(1.55,1.32,11*s,-2,z)
            yield from place(swing(),11*s,z,2 if s>0 else 0)
    yield from place(raft(),0,-72)
