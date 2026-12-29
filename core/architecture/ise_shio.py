"""Ise Shio — imagined votive tide terrace, not a historic mechanism. Y up, m."""
import trimesh
from .ise import sanctuary
from .garan import place
from .mino import sleeve
from .bonsho import rod
from .woolhall import block, cut_stock

BAYS = range(-72,73,8)


def rocker():
    """Square live arbor, cross-driven tapered keys, outboard round journals."""
    xs = [-1.8,-.7,-.5,.5,.7,1.8]
    ys = [-.25,-.1,.1,.25]
    def bevel(m):
        x,y,z = m.vertices.T
        lip = abs(abs(x)-.7)<1e-8
        x[lip] *= 1+.1*z[lip]
        return m
    yield 'lever',cut_stock([-.5,.5],[-.53,-.25,.25,.53],[-6.35,-.25,.25,6.35],
                            lambda i,j,k:j!=1 or k!=1)
    yield 'arbor',bevel(cut_stock(xs,ys,[-.25,.25],lambda i,j,k:not(i%2 and j==1)))
    for s,i in [(-1,1),(1,3)]:
        yield 'key',bevel(cut_stock(xs[i:i+2],ys[1:3],[-.8,-.25,.25,.8],lambda *p:True))
        yield 'journal',sleeve(.8,.25,.43,True).apply_translation([1.4*s,0,0])
        for side in (-1,1):
            yield 'stud',rod((.5*side,0,s*6),(.6*side,0,s*6),.13)


def motion():
    yield 'sea',block(-87,87,-6,0,-25,46)
    for x in BAYS:
        for r,m in rocker():
            yield r,m.apply_translation([x,10,0])
        for s,y in [(-1,.55),(1,7)]:
            z = s*6
            yield 'float' if s<0 else 'tray',block(x-1.65,x+1.65,y-(1.1 if s<0 else .2),y,z-1,z+1)
            for a in (-1,1):
                for b in (-1,1):
                    yield 'cord',rod((x+.55*a,10,z),(x+1.48*a,y,z+.9*b),.046)
            if s>0:
                for a in (-.87,.87):
                    m = trimesh.creation.cone(.72,1.05,sections=24)
                    m.vertices[:] = m.vertices[:,[1,2,0]]
                    yield 'salt',m.apply_translation([x+a,y,z])
            else:
                for a in (-1,1):
                    yield 'band',block(x+a-.1,x+a+.1,-.59,.59,z-1.04,z+1.04)


def members():
    for x in range(-76,77,4):
        for z in range(0,41,5):
            yield 'pile',rod((x,-5,z),(x,3.2,z),.44)
        yield 'summer',block(x-.36,x+.36,3.2,3.75,-2,42)
    for i in range(308):
        x = i*.5-77
        yield 'deck',block(x,x+.5,3.75,4,-2,42)
    for x in range(-60,61,30):
        scale = 1.32 if not x else 1
        for a in (-1.5,0,1.5):
            p = [x+a*scale,4+4.2*scale,27.5]
            yield "tray",block(-.65,.65,0,.17,-.65,.65).apply_translation(p)
            m = trimesh.creation.cone(.56,.9,sections=24)
            m.vertices[:] = m.vertices[:,[1,2,0]]
            yield "offering",m.apply_translation([p[0],p[1]+.17,p[2]])
        for r,m in place(sanctuary(),x,25,scale=1.32 if not x else 1):
            yield r,m.apply_translation([0,4,0])
    for x in BAYS:
        for s in (-1,1):
            a = x+s*1.4
            yield 'standard',block(a-.36,a+.36,4,9.32,-.54,.54)
            yield 'bearing',sleeve(.72,.44,.68,False,True).apply_translation([a,10,0])
            for z in (-1,1):
                yield 'brace',rod((a,4,1.72*z),(a,8,.45*z),.16)
    yield from motion()
