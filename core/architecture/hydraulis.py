"""Hydraulis: a mountain water organ in the forecourt of the triconch."""
from collections import Counter
from math import ceil, pi
import numpy as np
from trimesh.creation import annulus
from .historic import sector_mesh
from .sinai import station
from .stone_routes import blocked


BRASS = (225, 158, 67, 255)
COPPER = (70, 145, 138, 255)


def hydraulis(c):
    z = c.z0-c.narthex-c.outer

    def bed(tag,x,v,w,d,y,h,role='pier'):
        c.ashlar(role,(x,(y+h)/2,z+v),(w,h-y,d),organ=tag)

    def tube(tag,a,b,r,color=COPPER):
        def cast(m):
            m.apply_translation([0,0,z])
            c.mesh('cornice',m,organ=tag)
            p = c.placements[-1]
            p.material = color
            p.substance = 'bell-bronze' if color == BRASS else 'copper-sheet'

        if r>1:
            for i in range(4):
                for k in range(2):
                    cast(sector_mesh(a[0],a[2],.72*r,r,i*pi/2,(i+1)*pi/2,
                                     a[1]+k,a[1]+k+1,segments=4))
            return
        n = ceil(np.linalg.norm(np.subtract(a,b))/1.5) if r>.35 else 1
        points = np.linspace(a,b,n+1)
        for start,end in zip(points,points[1:]):
            cast(annulus(r*.72,r,segment=np.array([start,end]),sections=16))

    def terrace(tag,a,b,y):
        if y>.4:
            c.shell('platform',-16,16,z+a,z+b,0,y-.4,.7,organ='scarp')
        c.slab('floor',-16,16,z+a,z+b,y-.4,y,.85,organ=tag)

    terrace('stage',-14,0,.4)
    station(c,0,z-7,.4,0)
    # Split the concentric ranks on the processional axis.
    for row in range(6):
        r = 5+.75*row
        for i in range(24):
            if 10<=i<14:
                continue
            for k in range(row+1):
                m = sector_mesh(0,z-7,r,r+.75,i*pi/24,(i+1)*pi/24,.4+.35*k,.75+.35*k)
                c.mesh('cornice' if k==row else 'pier',m,organ=('bench',row,i))

    for j in range(3):
        v,y = -14-10*j,.4+2*j
        terrace(('floor',j),v-10,v,y)
        for k in range(10):
            bed(('step',j,k),0,v-6.2-.4*k,4,.4,y,y+.2*(k+1),'floor')
        for s in (-1,1):
            # Two bays per rank; a stone screen shields the keyboard from spray.
            for x in (5,11):
                for u in (.5,5,9.5):
                    bed('post',s*x,v-u,1,1,y,y+5)
                for i in range(2):
                    c.arch('window_arch','z',z+v-2.75-4.5*i,s*x,1.75,y+5,.5,
                           f'hydraulis.{s}.{x}.{j}.{i}',1)
                bed('beam',s*x,v-5,1,10,y+7.25,y+7.7,'cornice')
            for k in range(11):
                bed('lintel',8*s,v-.5-.9*k,6,.45,y+7.7,y+8.15,'cornice')
            bed(('chest',s,j),s*8,v-5,2,8,y,y+1.2,'platform')
            for k in range(19):
                u = v-1.4-.4*k
                top = y+6.95-.32*abs(9-k)-.35*j
                tube(('flue',s,j,k),(8*s,y+1.2,u),(8*s,top,u),.167,BRASS)
                tube('lip',(8*s,top-.18,u),(8*s,top,u),.19)
                bed('key',6.65*s,u,.7,.29,y+.88,y+1.04,'floor')
            # Inverted air bell in a water bath, coupled to the wind chest.
            u = v-3
            bed('bath',13*s,u,3,3,y,y+.65,'platform')
            tube(('bell',s,j),(13*s,y+.65,u),(13*s,y+2.65,u),1.15,BRASS)
            bed('lid',13*s,u,2.4,2.4,y+2.65,y+2.9,'cornice')
            tube(('wind',s,j),(12.2*s,y+1,u),(9*s,y+1,u),.18)
            tube(('supply',s,j),(13*s,y+2.9,u),(13*s,y+3.8,u),.35)
            tube(('main',s,j),(13*s,y+3.8,u),(13*s,y+3.8,u-10),.35)
            tube(('drop',s,j),(13*s,y+3.8,u-10),(13*s,y+5.8,u-10),.35)
            bed('saddle',13*s,u-5,1,1,y,y+3.45)
            bed('curtain',15.5*s,v-5,1,10,y,y+3)
            for k in range(5):
                bed('tooth',15.5*s,v-1-2*k,1,1,y+3,y+4)

    terrace('gate',-54,-44,6.4)
    # Seven barrels under the low leg of the inverted siphon.
    for j in range(7):
        x = 6*(j-3)
        for s in (-1,1):
            bed('pier',x+2.7*s,-50,.6,4,6.4 if abs(x+2.7*s)<16 else 0,10)
        for lane in range(4):
            c.arch('window_arch','x',x,z-51.5+lane,2.4,10,.6,f'hydraulis.bridge.{j}.{lane}',1)
        bed(('deck',j),x,-50,6,4,13,13.4,'floor')
        bed('parapet',x,-51.75,6,.5,13.4,14.5)
        for k in range(3):
            bed('tooth',x-2+2*k,-51.75,1,.5,14.5,15.5)
        for side in (-1,1):
            bed('cradle',x+2*side,-49,.75,1.2,13.4,16)
        tube(('barrel',j),(x-3,16.6,-49),(x+3,16.6,-49),.6)
    for s in (-1,1):
        tube(('tap',s),(13*s,10.2,-47),(13*s,16.6,-49),.35)
        bed('abutment',24*s,-50,6,8,0,13.4)
        h = 21+s
        bed('tower',24*s,-48,6,4,13.4,h)
        tube(('riser',s),(21*s,16.6,-49),(21*s,h+.6,-49),.6)
        tube(('head',s),(21*s,h+.6,-49),(27*s,h+.6,-49),.6)
        for t in (-1,1):
            bed('coping',24*s,-48+1.7*t,6,.6,h,h+1.4)
            for k in range(3):
                bed('tooth',s*24+2*k-2,-48+1.7*t,1,.6,h+1.4,h+2.4)
        bed('approach',18.5*s,-28,5,32,0,.4,'floor')
        for k in range(65):
            bed(('watch',s,k),18.5*s,-22.2-.4*k,4,.4,0,.6+.2*k,'floor')


def intact(parts):
    counts = Counter()
    keys = set()
    for p in parts:
        d = p.parameters
        counts[d.get('organ')] += 1
        if d.get('sinai')=='cap':
            counts['cap'] += 1
        if d.get('keystone') and str(d.get('opening_id')).startswith(('sinai.','hydraulis.')):
            keys.add(d['opening_id'])
    return (len(keys)==56 and counts['cap']==288 and
            all(counts['deck',j] and counts['barrel',j]==4 for j in range(7)) and
            all(counts['bell',s,j]==8 for s in (-1,1) for j in range(3)) and
            all(counts['step',j,k] for j in range(3) for k in range(10)) and
            all(counts[t,s] for t in ('tap','riser','head') for s in (-1,1)) and
            all(counts['watch',s,k] for s in (-1,1) for k in range(65)) and
            all(counts[t,s,j] and all(counts['flue',s,j,k] for k in range(19))
                for s in (-1,1) for j in range(3)
                for t in ('chest','bell','wind','supply','main','drop')))


def route():
    for u in np.arange(.2,14,.25):
        yield 0,-u,.4
    for j in range(3):
        v,y = -14-10*j,.4+2*j
        for k in range(24):
            yield 0,v-.25*k,y
        for s in (-1,1):
            for x in np.arange(.25,6.25,.25):
                yield s*x,v-2.75,y
        for k in range(10):
            yield 0,v-6.2-.4*k,y+.2*(k+1)
    for u in np.arange(44,54,.25):
        yield 0,-u,6.4
    for s in (-1,1):
        for x in np.arange(0,18.51,.25):
            yield s*x,-13,.4
        for u in np.arange(13,22,.25):
            yield 18.5*s,-u,.4
        for k in range(65):
            yield 18.5*s,-22.2-.4*k,.6+.2*k
        for u in np.arange(48,50.51,.25):
            yield 18.5*s,-u,13.4
    for x in np.arange(-18.5,18.51,.25):
        yield x,-50.5,13.4


def faults(tri,z):
    yield from blocked(tri[tri[:,:,2].min(1)<z]-[0,0,z],route())
