"""The Physic Garden: an ambulatory between two beds and an axial Sainte-Chapelle."""
from math import pi
import numpy as np
from .cathedral import pointed_arc
from .infirmary import site
from .ribvault import web_courses


def precinct(c,x,z):
    def stone(part,u,v,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z+v),(w,h,d),register=part)

    def bay(part,u,v,height,rise):
        spring = c.b+height
        arc = pointed_arc(2,rise,8)
        profile = [(1+a/2,spring+b) for a,b in arc[:9]]
        for course,m in web_courses(profile,2,z+v-2,z+v+2,.19):
            m.apply_translation((x+u,0,0))
            c.mesh('cloister_web',m,construction='ashlar stack',unit='web',
                   register=part,cell=(u,v),course=course)
        for s in (-1,1):
            for half in (arc[:9],arc[8:]):
                c.rib('cloister_rib',[(x+u+a,spring+b,z+v+s*a) for a,b in half],.13)
        stone('boss',u,v,height+rise-.26,.46,.46,.38,'pier_capital')
        return arc

    # Deduplicate formerets and shared springers of the twelve-cell ring.
    posts,edges = set(),set()
    for i in range(4):
        for j in range(4):
            if i in (1,2) and j in (1,2):
                continue
            u,v = 8.6+4*i,6+4*j
            stone('walk',u,v,-c.b,4,4,c.b,'cloister_floor')
            arc = bay('garden_web',u,v,2.8,2.45)
            for a in (-2,2):
                edges.update([(round(u+a,1),v,True),(u,v+a,False)])
                for b in (-2,2):
                    posts.add((round(u+a,1),v+b))
    for u,v in sorted(posts):
        for y,w,h in [(0,.8,.34),(.34,.46,2.14),(2.48,.84,.32)]:
            stone('garden_pier',u,v,y,w,w,h)
    for u,v,along in sorted(edges):
        c.rib('cloister_rib',[(x+u+(0 if along else a),c.b+2.8+b,
                              z+v+(a if along else 0)) for a,b in arc],.18)
    for u in (12.6,16.6):
        for v in (10,14):
            for s in (-1,1):
                stone('herb_bed',u+s*1.34,v,-c.b,.2,2.88,c.b+.38)
                stone('herb_bed',u,v+s*1.34,-c.b,2.48,.2,c.b+.38)

    # Three high choir bays, with a blind pointed lunette over the low ward portal.
    stone('choir',0,30.9,-c.b,5.2,12.6,c.b,'cloister_floor')
    spring = c.b+6.8
    for j in range(3):
        v = 26.6+j*4
        arc = bay('chapel_web',0,v,6.8,3.1)
        for s in (-1,1):
            stone('dado',2.3*s,v,0,.6,4,1.6)
            c.window('clerestory_frame',x+2.3*s,c.b+1.6,z+v,4,5.2,.6,pi/2,lights=3)
            c.rib('cloister_rib',[(x+2*s,spring+b,z+v+a) for a,b in arc],.16)
            for half in (arc[:9],arc[8:]):
                c.plate('wall_spandrel',np.vstack((half,[0,0])),.6,x+2.3*s,spring,z+v,pi/2)
    for j in range(4):
        v = 24.6+j*4
        c.rib('cloister_rib',[(x+a,spring+b,z+v) for a,b in arc],.18)
        for s in (-1,1):
            for k in range(4):
                reach = 1.6-.35*k
                stone('spur',s*(2.6+reach/2),v+.3,1.7*k,reach,.6,1.7,'cloister_spur')
            c.profiled_prism('pinnacle',x+2.875*s,spring,z+v+.3,.55,.55,2.3)
    stone('head',0,24.3,4.2,4,.6,2.6)
    stone('reredos',0,36.9,0,5.2,.6,1.6)
    c.window('clerestory_frame',x,c.b+1.6,z+36.9,4,5.2,.6,lights=3)
    for s in (-1,1):
        stone('quoin',2.3*s,36.9,1.6,.6,.6,5.2)
    for v in (24.3,36.9):
        for half in (arc[:9],arc[8:]):
            c.plate('wall_spandrel',np.vstack((half,[0,0])),.6,x,spring,z+v)
    for j in range(3):
        stone('gradus',0,32.8+.4*j,0,4,.4,.16*(j+1))
    stone('sanctuary',0,35.2,0,4,2.8,.48)
    for s in (-1,1):
        stone('altar_leg',s*.82,35.4,.48,.32,.72,.91)
    stone('mensa',0,35.4,1.39,2.4,.88,.18,'pier_capital')


def faults(c,boxes):
    x,z = site(c)
    lo,hi = np.asarray(boxes).transpose(1,0,2)-[x,c.b,z]

    def check(u,v,w,d,y=0):
        if ((lo<[u+w,y+2.04,v+d]) & (hi>[u-w,y+.001,v-d])).all(1).any():
            yield 'blocked',u,v
        if not ((abs(hi[:,1]-y)<1e-5) & (lo[:,0]<=u+1e-5) & (hi[:,0]>=u-1e-5)
                & (lo[:,2]<=v+1e-5) & (hi[:,2]>=v-1e-5)).any():
            yield 'unsupported',u,v

    for v in (6,18):
        for u in np.arange(.25,20.6,.5):
            yield from check(u,v,.25,.38)
    for u in (8.6,20.6):
        for v in np.arange(6.25,18,.5):
            yield from check(u,v,.6,.25)
    for v in np.arange(.25,32.5,.5):
        yield from check(0,v,.6,.25)
    for j in range(3):
        yield from check(0,32.8+.4*j,.6,.199,.16*(j+1))
    yield from check(0,34.35,.6,.54,.48)
