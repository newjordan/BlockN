"""Kanazawa Hana — imagined castle snow garden, metres Y up.
Each pine carries a kinetic yukitsuri flower. Ideal point lashings, rigid stays.
"""
import numpy as np
from . import renritsu
from .garan import gallery, place
from .kanazawa_tsuri import pine, pole
from .woolhall import block, cut_stock

ISLANDS = [(20+16*i,-26-5*abs(i)) for i in range(-3,4)]
RAYS = 24
BASE = 6


def collar(w=.075):
    """Four hinoki rails; alternating end laps pierced by square pegs."""
    grid = [-.76,-.49-w,-.49+w,-.22,.22,.49-w,.49+w,.76]
    for i in range(4):
        rail = cut_stock(grid,[-.3,0,.3],grid[4:],lambda a,b,c:
                         (a==3 or (a<3)==(b==0)) and not(c==1 and a in (1,5)))
        peg = block(.49-w,.49+w,-.3,.41,.49-w,.49+w)
        yield from place([('lap',rail),('peg',peg)],0,0,i)


def flange():
    grid = [-.85,-.22,.22,.85]
    yield 'table',cut_stock(grid,[-.48,-.3],grid,lambda i,j,k:i!=1 or k!=1)
    for a in np.arange(RAYS)*2*np.pi/RAYS:
        d = np.array([np.cos(a),0,np.sin(a)])
        yield 'eye',pole(.8*d+[0,-.39,0],1.34*d+[0,-.39,0],.088)


def motion(t,bay):
    h = 12-2*np.cos(t*np.pi/4-bay*np.pi/3)
    rise = (h*h+6**2-9**2)/(2*h)
    return h,np.arccos(rise/6),np.arccos((rise-h)/9)


def groups():
    for x,z in ISLANDS:
        origin = np.array([x,BASE,z])
        yield origin,list(collar())+list(flange())
        for a in np.arange(RAYS)*2*np.pi/RAYS:
            pivot = origin+1.3*np.array([np.cos(a),0,np.sin(a)])-[0,.39,0]
            yield pivot,[('bamboo',pole((0,0,0),(0,6,0),.065)),
                         ('tassel',pole((0,6,0),(0,6.4,0),.144))]
            yield pivot,[('hemp',pole((0,0,0),(0,9,0),.043))]


def members():
    yield from renritsu.members()
    yield 'ice',block(-39,79,-1,0,-59,-14)
    yield from place(gallery(-56,56),20,-54)
    for x,z in ISLANDS:
        yield 'snow',pole((x,0,z),(x,.38,z),7)
        yield from place(pine(),x,z)
        yield "stop",cut_stock([-.4,-.2,.2,.4],[BASE-.7,BASE-.48],[-.4,-.2,.2,.4],lambda i,j,k:i!=1 or k!=1)
        for role,m in flange():
            yield role,m.apply_translation([x,BASE,z])
        for j in range(-51,int(z-6)):
            for k in range(4):
                yield 'board',block(x-1.5,x+1.5,0,.38,j+k/4,j+k/4+.245)
            if j%3==0:
                for u in (x-1.38,x+1.38):
                    yield 'red',pole((u,.38,j),(u,1.5,j),.09)
                    yield 'lamp',pole((u,1.5,j),(u,2,j),.24)
    yield from flowers()


def flowers():
    # Bake opening pose for static consumers.
    for j,(p,parts) in enumerate(groups()):
        bay,i = divmod(j,1+2*RAYS)
        h,b,s = motion(0,bay)
        for role,m in parts:
            if i:
                a = ((i-1)//2)*2*np.pi/RAYS
                y = m.vertices[:,1].copy()
                d = np.array([np.cos(a),0,np.sin(a)])
                # Turn around Y first, then tip in the radial plane.
                r = m.vertices[:,0].copy()
                u = m.vertices[:,2].copy()
                theta = b if i%2 else s
                m.vertices[:] = (np.outer(r*np.cos(theta)+y*np.sin(theta),d)
                                 +np.outer(u,[-d[2],0,d[0]]))
                m.vertices[:,1] = y*np.cos(theta)-r*np.sin(theta)
            yield role,m.apply_translation(p+[0,h if not i%2 else 0,0])
