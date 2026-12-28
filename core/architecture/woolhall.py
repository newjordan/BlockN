"""East Anglian wool exchange. Fourteen bays, open cloth market below the guild."""
from itertools import product
import numpy as np
import trimesh
from .kigumi import block


BENTS = range(-35,36,5)


def cut_stock(xs, ys, zs, keep):
    """Skin only exposed faces of a rectilinear cutting grid, including bore walls."""
    axes = xs,ys,zs
    cells = {p for p in product(*(range(len(a)-1) for a in axes)) if keep(*p)}
    points, faces = {}, []
    for p in sorted(cells):
        for d,s in product(range(3),(-1,1)):
            q = list(p)
            q[d] += s
            if tuple(q) in cells:
                continue
            corners = []
            for u,v in ((0,0),(1,0),(1,1),(0,1)):
                r = list(p)
                r[d] += s>0
                r[(d+1)%3] += u
                r[(d+2)%3] += v
                corners.append(points.setdefault(tuple(a[i] for a,i in zip(axes,r)),len(points)))
            a,b,c,e = corners[::s]
            faces.extend(((a,b,c),(a,c,e)))
    return trimesh.Trimesh(list(points),faces,process=False)


def crown():
    """Through tenon foot, pierced across the cheeks for a square oak trenail."""
    y = [10,10.29,10.41,10.7]
    yield 'tie',cut_stock([-10,-.2,-.06,.06,.2,10],y,[-.35,-.14,.14,.35],
                          lambda i,j,k: not (k==1 and 1<=i<=3 or i==2 and j==1))
    yield 'crown',cut_stock([-.32,-.2,-.06,.06,.2,.32],[9.86,*y[1:],15.6],
                            [-.32,-.14,.14,.32],lambda i,j,k: j==3 or
                            (k==1 and 1<=i<=3 and not (i==2 and j==1)))
    yield 'peg',block(-.06,.06,10.29,10.41,-.54,.54)


def brace(x,y,z,run,rise):
    m = block(-.11,.11,0,rise,-.12,.12)
    m.vertices[:,0] += run*m.vertices[:,1]/rise
    return m.apply_translation((x,y,z))


def members():
    joint = list(crown())
    for z in BENTS:
        for role,m in joint:
            yield role,m.copy().apply_translation((0,0,z))
        for x in (-8,-3,3,8):
            yield 'pad',block(x-.48,x+.48,0,.5,z-.48,z+.48)
            yield 'oak',block(x-.28,x+.28,.5,4.4,z-.28,z+.28)
            for s in (-1,1):
                yield 'knee',brace(x,2.6,z,s*1.75,1.8)
        yield 'jetty',block(-10,10,4.4,4.94,z-.32,z+.32)
        for s in (-1,1):
            x = s*9.6
            yield 'oak',block(x-.28,x+.28,5.1,10,z-.28,z+.28)
            yield 'knee',brace(x,7.6,z,-s*2.6,2.4)
            if abs(z+2*s)<35:
                strut = block(-.12,.12,13,15.6,z-.11,z+.11)
                strut.vertices[:,2] += s*(strut.vertices[:,1]-13)*2/2.6
                yield 'soul',strut
            if abs(z)==35:
                for i in range(19):
                    x = s*(i+.5)*.5
                    yield 'gable',block(x-.248,x+.248,10.7,19.25-.9*abs(x),z-.09,z+.09)
    for x in (-8,-3,3,8):
        for z in list(BENTS)[:-1]:
            yield "runner",block(x-.2,x+.2,4.4,4.65,z+.32,z+4.68)
    for i in range(140):
        z = -35+i*.5
        if i%10 not in (0,1,9):
            yield 'joist',block(-10,10,4.65,4.94,z-.09,z+.09)
        yield 'board',block(-10,10,4.94,5.1,z,z+.495)
    for i in range(3,178):
        z = -36+i*.4
        yield 'collar',block(-3.75,3.75,16,16.24,z,z+.12)
    yield 'plate',block(-.24,.24,15.6,16,-35.5,35.5)
    for s in (-1,1):
        for i in range(14):
            z = -35+5*i
            for j in range(10):
                a = z+j*.5
                x = s*9.6
                yield 'stud',block(x-.12,x+.12,5.1,10,a-.07,a+.07)
                for lo,hi in [(5.1,6.7),(9,10)]:
                    yield 'lime',block(x-.06,x+.06,lo,hi,a+.07,a+.43)
                yield 'glass',block(x-.035,x+.035,6.7,9,a+.07,a+.43)
                for h in range(1,6):
                    y = 6.7+h*.38
                    yield 'lead',block(x-.07,x+.07,y,y+.024,a+.07,a+.43)
            for y in (6.6,9):
                yield 'rail',block(x-.16,x+.16,y,y+.13,z,z+5)
            if s<0:
                continue
            yield 'counter',block(-7,7,1,1.2,z+2,z+3)
            for a in (-6,-2,2,6):
                yield 'leg',block(a-.12,a+.12,0,1,z+2,z+3)
            for a in range(-6,7,2):
                yield 'cloth',block(a-.7,a+.7,1.2,1.5,z+2.1,z+2.9)
        for i in range(180):
            z = -36+i*.4
            for j in range(33):
                a,b = sorted((s*j/3,s*(j+1)/3))
                m = block(a,b,19.8,19.91,z,z+.396)
                m.vertices[:,1] -= .9*np.abs(m.vertices[:,0])
                yield ('clay' if (i+3*j)%5 else 'rust'),m
            m = block(min(0,s*11),max(0,s*11),19.52,19.8,z,z+.12)
            m.vertices[:,1] -= .9*np.abs(m.vertices[:,0])
            yield 'spar',m
        for z in (-35,35,-25,25):
            for i in range(19):
                x = s*(i+.5)*.5
                if abs(x)>1.5:
                    yield 'lime',block(x-.25,x+.25,5.1,10,z-.1,z+.1)
                    yield 'stud',block(x-.07,x+.07,5.1,10,z-.14,z+.14)
        for i in range(30):
            z = 35+i*.32
            y = 5.1-i*.17
            yield 'tread',block(-1.5,1.5,y-.15,y,z,z+.32).apply_scale([1,1,s])
