"""Kanazawa Uchiba — imagined goldbeaters' nave, metres, Y up.
Opposing batteries beat in canon. Prescribed lift and free-drop timing,
not a simulation of the drive or the deformation of the packet.
"""
import numpy as np
from .garan import place
from .kigumi import block, sori, tokyo, wedged_bent
from .woolhall import cut_stock
from .mino import sleeve
from .bonsho import rod


BAYS = range(-30,31,4)
H = 2.4


def stock(draft=.05):
    """Two opposed keys driven along Z through the twin tenons of a saddle."""
    X = [-.4,-.34,-.29,-.11,-.06,.06,.11,.29,.34,.4]
    Y = [0,1.44,1.56,1.72,1.84,2]
    Z = [-.4,-.15,.15,.4]
    def tongue(i,j,k):
        return j==4 or (j>0 and i in (1,2,3,5,6,7) and k==1)
    def slot(i,j,k):
        return j==2 and i in (2,6)
    for name,mesh in [('stile',cut_stock(X,Y,Z,lambda *p:not tongue(*p) and not slot(*p))),
                      ('saddle',cut_stock(X,Y,Z,lambda *p:tongue(*p) and not slot(*p))),
                      ('west',block(-.29,-.11,1.56,1.72,-.64,.64)),
                      ('east',block(.11,.29,1.56,1.72,-.64,.64))]:
        x,y,z = mesh.vertices.T
        top = y==1.72
        y[top] += draft*np.sign(x[top])*z[top]
        yield name,mesh
    yield 'bearing',sleeve(.8,.205,.4,False,True).apply_translation([0,H,0])


def hammer():
    yield 'arbor',block(-1.5,1.5,-.12,.12,-.12,.12)
    for s in (-1,1):
        yield 'journal',sleeve(.8,.12,.2,True).apply_translation([s,0,0])
    yield 'boss',sleeve(.44,.12,.3,True,True)
    yield 'haft',block(-.18,.18,-.16,.16,.3,2.68)
    yield 'tail',block(-.18,.18,-.16,.16,-1.9,-.3)
    yield 'shoe',block(-.32,.32,-.86,.38,2.68,3.32)
    yield 'die',block(-.3,.3,-1,-.86,2.7,3.3)
    for y in (-.67,.19):
        for s in (-1,1):
            yield 'gold',block(.32*s-(s<0)*.04,.32*s+(s>0)*.04,y,y+.1,2.68,3.32)


def pivots():
    for s in (1,-1):
        for x in BAYS:
            yield 1-s,np.array([x,H,-6*s]),np.array([s,0,0])


def stroke(time,index):
    phase = (time/2-index/16)%1
    return -.58*np.where(phase<.75,np.sin(phase*np.pi/1.5)**2,1-((phase-.75)*4)**2)


def moving():
    for turn,p,_ in pivots():
        for r,m in place(hammer(),p[0],p[2],turn):
            yield r,m.apply_translation([0,H,0])


def members():
    yield 'court',block(-40,40,-.8,-.24,-21,21)
    for i in range(180):
        x = -36+i*.4
        yield 'board',block(x,x+.4,-.24,0,-16,16)
    for _,(x,_,z),_ in pivots():
        for dx in (-1,1):
            yield from place(stock(),x+dx,z)
        a = z/2
        yield 'anvil',block(x-.66,x+.66,0,1.2,a-.66,a+.66)
        for j in range(10):
            yield 'gold' if j%2 else 'paper',block(x-.46,x+.46,1.2+j*.02,1.22+j*.02,a-.46,a+.46)
    # Three nested longitudinal frames. Lower hips stop at the next clerestory.
    for level,(b,h) in enumerate([(14,8),(10,15),(4,23)]):
        a = b+20
        for x in range(-a,a+1,2):
            if (x+a)%4==0:
                yield from place(wedged_bent(b,0,0,h),x,0,1)
                for s in (-1,1):
                    yield from tokyo(x,h,s*b,s)
            if level==2 and abs(x)<=20 and x%4==0:
                yield 'king',block(x-.14,x+.14,h-.39,30,-.16,.16)
        for s in (-1,1):
            z = b*s
            yield 'plate',block(-a,a,h+.64,h+.94,z-.18,z+.18)
            for y in (h-2.8,h-1):
                yield 'gold',block(-a,a,y,y+.14,z-.12,z+.12)
            for x in np.arange(-a+.3,a,.24):
                yield 'renji',block(x,x+.07,h-2.66,h-1,z-.06,z+.06)
            for z in range(-b+2,b,2):
                yield 'jamb',block(s*a-.18,s*a+.18,0,h-.65,z-.18,z+.18)
            for z in np.arange(-b,b,.25):
                yield 'renji',block(s*a-.05,s*a+.05,h-2.8,h-.65,z,z+.08)
        yield from sori(a+2,b+2,[6,8,5.98][level],[3,4,6.6][level],h+.4,rows=16)
    yield 'ridge',block(-21,21,30,30.68,-.31,.31)
    for s in (-1,1):
        # Gilt rising suns in the two upper gables.
        x = s*24.32
        yield 'gold',rod([x-.12,20,0],[x+.12,20,0],1.46)
        for t in np.arange(32)*np.pi/16:
            yield 'gold',rod(*([x,20+r*np.sin(t),r*np.cos(t)] for r in (1.44,2.55)),.072)
    yield from moving()
