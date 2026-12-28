"""Detached Gothic campanile: dogleg stair and two open sound stages."""
from math import pi
import numpy as np
import trimesh

from .abbey import entrance


def site(c):
    x, z = entrance(c)
    return x+21, z-11


def belfry(c):
    from .cathedral import pointed_arc
    x, z = site(c)
    deck = 12.96

    def block(u, y, v, w, h, d, role='cloister_pier'):
        c.ashlar(role, (x+u, c.b+y+h/2, z+v), (w,h,d), register='belfry')

    block(0,-c.b,0,8.5,c.b,8.5,'cloister_floor')
    c.arch('cloister_portal',x,c.b,z-3.6,2.6,4,.8,.25)
    c.portal_infill(x,z-3.6,2.6,4,4,c.b+4.32,depth=.8)
    if c.foundry:
        from .foundry import high_door
        high_door(c,x,z-3.6,.8)
        block(0,8,-3.6,8,deck-8,.8)
    else:
        block(0,4.32,-3.6,8,deck-4.32,.8)
    block(0,0,3.6,8,deck,.8)
    for s in (-1,1):
        block(s*3.6,0,0,.8,deck,6.4)
        for t in (-1,1):
            for k in range(3):
                reach = 1.2-.35*k
                block(s*(4+reach/2),4.32*k,t*3.5,reach,4.32,1,'cloister_spur')

    # Each stone tails 25 cm into its supporting wall. Turn across the
    # full width on deep landings; no upper floor across the last flight.
    for f in range(6):
        s = (-1)**f
        for i in range(12):
            top = .18*(12*f+i+1)
            c.add('cloister_floor',(x-s*2.625,c.b+top-.09,z+s*(.3*i-1.65)),
                  (1.65,.18,.3), belfry_step=12*f+i)
        block(0,2.16*(f+1)-.32,s*2.6,6.4,.32,1.6,'cloister_floor')
    block(-2.5,deck-.32,-.6,1.4,.32,2.4,'cloister_floor')

    for j in range(3):
        y = deck+5*j
        for s in (-1,1):
            block(0,y,s*3.65,8.5,.6,1.2,'tower_cornice')
            block(s*3.65,y,0,1.2,.6,6.1,'tower_cornice')
            for t in (-1,1):
                if j == 2:
                    c.spire(x+s*3.6,c.b+y+.6,z+t*3.6,1.15,4,'pinnacle')
                else:
                    block(s*3.6,y+.6,t*3.6,.8,4.4,.8)
        if j == 2:
            break
        pitch = 6.4/(2+j)
        a = pitch/2-.18
        rise = min(2.,a*1.58)
        arc = pointed_arc(a,rise,c.segments)+[0,4-rise]
        for side in (-1,1):
            for k in range(2+j):
                u = (k+.5)*pitch-3.2
                for dx,dz,angle in [(u,side*3.6,0),(side*3.6,u,pi/2)]:
                    args = (x+dx,c.b+y+.6,z+dz)
                    c.arch('tower_lancet',*args,2*a,4,.8,.17,angle)
                    for sign in (-1,1):
                        edge = sign*pitch/2
                        curve = [(sign*abs(p),q) for p,q in arc[:c.segments+1]]
                        c.plate('wall_spandrel',[(edge,0),(sign*a,0),*curve,(0,4.4),(edge,4.4)],
                                .8,*args,angle,register='sound')
        # Oak bearer seated into both spandrels. Hollow cast profiles.
        c.add('bell_beam',(x,c.b+y+4.8,z),(7,.35,.35))
        for i,r in enumerate((.44,.53,.48)):
            section = [(0,1.3),(.3,1.3),(.5,.45),(.82,0),(1,0),(1,.1),
                       (.64,.43),(.42,1.36),(.32,1.48),(0,1.48),(0,1.3)]
            bell = trimesh.creation.revolve(np.array(section)*r,sections=40)
            bell.apply_transform(trimesh.transformations.rotation_matrix(-pi/2,[1,0,0]))
            bell.apply_translation((x+1.65*(i-1),c.b+y+4.625-1.48*r,z))
            c.mesh('bell',bell,stage=j)
    block(0,23.56,0,8,.4,8,'cloister_web')
    c.spire(x,c.b+23.96,z,7,10)


def accessible(c, boxes):
    x,z = site(c)
    lo,hi = np.asarray(boxes).transpose(1,0,2)
    origin = np.array([x,c.b,z])
    near = (hi[:,0]>x-5)&(lo[:,0]<x+5)
    lo,hi = lo[near]-origin,hi[near]-origin

    def clear(p,q):
        return not ((lo<q)&(hi>p)).all(1).any()

    if not clear([-.55,.01,-4.4],[.55,2.05,-2]):
        return False
    for f in range(6):
        s = (-1)**f
        for i in range(12):
            y = .18*(12*f+i+1)
            u,v = -s*2.5,s*(.3*i-1.65)
            if not ((abs(hi[:,1]-y)<1e-4)&(lo[:,0]<u)&(hi[:,0]>u)&(lo[:,2]<v)&(hi[:,2]>v)).any():
                return False
            if not clear([u-.45,y+.001,v-.145],[u+.45,y+2.02,v+.145]):
                return False
        if not clear([-2.95,y+.001,s*2.45-.45],[2.95,y+2.02,s*2.45+.45]):
            return False
    for j in range(2):
        for u in np.linspace(-3.2,3.2,2+j,endpoint=False)+3.2/(2+j):
            p,q = [u-.3,14+5*j,-4.1],[u+.3,15+5*j,4.1]
            if not clear(p,q) or not clear(p[::-1],q[::-1]):
                return False
    return True
