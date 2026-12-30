"""Málaga: imagined Andalusi tide gate at the foot of a mountain leat."""
from math import cos, sin, tau
from .andalusi import Mosque, Lights, hull, STONE_PALE
from .schema import BuildRequest, ArchitectInfo, BuildDocument
from .compiler import compile_document
from .stone_routes import blocked


WATER = (40,154,165,255)
COPPER = (169,91,37,255)


def route():
    for x in (-1,0,1):
        for i in range(80):
            yield x,-31.7+.6*i,min(8,(i+1)*.2)


def faults(tri):
    yield from blocked(tri,route())


def build():
    m = Mosque(BuildRequest(product='andalusi-mosque',detail='concept'))
    m.pitch,m.stretch,m.T,m.y_f = .5,1.25,1,0

    def block(role,x,y,z,w,h,d,color=None,**tags):
        if role in ('paving','column_base') and max(w,h,d)>2:
            start = len(m.placements)
            m.ashlar(role,(x,y+h/2,z),(w,h,d),**tags)
            if color:
                for part in m.placements[start:]:
                    part.material = color
            return
        m.add(role,(x,y+h/2,z),(w,h,d),**tags)
        if color:
            m.placements[-1].material = color

    # Two smaller horseshoes per lower span. Three parallel rings across the bed.
    for tier,n,y,top,r,spring in [(0,6,0,11,3.2,6),(1,12,11,20,1.48,17)]:
        lights = Lights(y)
        for j in range(n):
            lights.arch(-24+(j+.5)*48/n,r,y,spring,.4,f'leat.{tier}.{j}','arcade_arch',.4)
        for z in (-1,0,1):
            m.wall('wall','x',-48,z,48,y,top,lights)
    for s in (-1,1):
        m.ashlar('capital',(-48,20.5,s*1.25),(48,1,.5))
    for i in range(48):
        block('paving',-71.5+i,20,0,1,.65,2,WATER,flow=i)
    # Open rock-backed terrace shells: retain the sides rather than filling the hill.
    for i in range(4):
        x,y = -22+4*i,18-3*i
        for s in (-1,1):
            m.wall('wall','x',x,3.5*s,4,0,y+1.4)
            m.wall('wall','z',s*2.25,x+.25,3.5,0,y)
        m.ashlar('column_base',(x,y-.25,0),(4,.5,6))
        for s in (-1,1):
            m.ashlar('pier',(x-1.75,(y+3)/2,s*2),(.5,y+3,2))
        rise = 3 if i else 2
        m.ashlar('wall',(x-1.75,(y+rise)/2,0),(.5,y+rise,2))
        block('paving',x-1.75,y+rise,0,.5,.65,2,WATER,lip=i)
        block('paving',x-1.45,y+.65,0,.1,rise,2,WATER,flow=48+2*i)
        block('paving',x+.3,y,0,3.4,.65,6,WATER,flow=49+2*i)
    block('paving',-7.9,.85,0,.2,8.8,2,WATER)
    # Tide channel and two abutments carrying the road over the mill.
    for s in (-1,1):
        m.ashlar('pier',(0,4,s*5.5),(16,8,5))
    m.ashlar('column_base',(.2,7.55,0),(15.6,.9,6))
    block('paving',4,0,0,24,.85,6,WATER)
    for s in (-1,1):
        m.ashlar('wall',(12,1,3.5*s),(8,2,1))
    # Wheel lies across the ebb; paired shrouds share the same radial bed cuts.
    block('finial',0,3.3,0,.6,.6,7)
    for k in range(32):
        a,b = k*tau/32,(k+1)*tau/32
        for s in (-1,1):
            m.mesh('finial',hull([(r*cos(t),3.6+r*sin(t),s*z) for t in (a,b)
                                  for r in (2.6,2.85) for z in (1.65,1.95)]),shroud=(s,k))
        for r,R,w,d in [(2.65,3.25,.1,2.2)]+([(.2,2.7,.24,.24)] if k%4==0 else []):
            m.mesh('finial',hull([(u*cos(a)-v*sin(a),3.6+u*sin(a)+v*cos(a),z)
                                  for u in (r,R) for v in (-w,w) for z in (-d,d)]),blade=k)
            m.placements[-1].material = COPPER
    # Portal and paired flanking lights under a continuous clerestory.
    for s in (-1,1):
        for axis,length in [('x',16),('z',14)]:
            lights = Lights(8)
            if axis=='z' and s<0:
                lights.arch(0,1.1,8,10,.3,'tailrace','door_arch')
            if axis=='x':
                lights.arch(0,3,8,13,.6,f'portal.{s}','door_arch',.9)
            for j in (-5,5):
                lights.arch(j,.78,10,14,.28,f'slit.{axis}.{s}.{j}','window_arch',.24)
            for j in range(-3,4):
                lights.arch(j*1.9,.6,18,19.8,.25,f'light.{axis}.{s}.{j}','window_arch',.2)
            m.wall('wall',axis,0,s*7.5,length,8,22,lights)
        for x in (-10,10):
            z = s*10
            loops = [(j*tau/12,20,.36,22,.18,f'loop.{x}.{s}.{j}') for j in range(12)]
            m.curved('minaret_wall',(x,z),3.6,0,24,loops,thick=.85)
            m.radial('capital',(x,z),2.6,3.85,24,24.6)
            for j in range(16):
                m.radial('minaret_wall',(x,z),2.8,3.7,24.6,26,arc=(j*tau/16,j*tau/16+.22))
    for k in range(64):
        for j in range(4):
            pts = []
            for t in (k*tau/64,(k+1)*tau/64):
                edge = 8/max(abs(cos(t)),abs(sin(t)))
                for f in (j/4,(j+1)/4):
                    for inner,y in ((7.4,22),(7,23)):
                        r = inner+(edge-inner)*f
                        pts.append((r*cos(t),y,r*sin(t)))
            m.mesh('capital',hull(pts))
    top,_ = m.dome('dome',(0,0),23,7.6,.55)
    for k in range(8):
        a = k*tau/8
        offset = 7.05*sin(tau/16)
        def bed(j):
            t = j*tau/64
            for r in (6,6.58):
                u = r*cos(t)
                for v in (offset-.16,offset+.16):
                    yield u*cos(a)-v*sin(a),23+r*sin(t),u*sin(a)+v*cos(a)
        for j in range(32):
            m.mesh('dome_rib',hull([*bed(j),*bed(j+1)]),rib=(k,j))
    m.drum('cupola',0,0,top,top+.6,.9,.9,sides=8)
    block('finial',0,top+.6,0,.22,2,.22)
    for i in range(40):
        z = -31.7+.6*i
        block('column_base',0,i*.2,z,5,.2,.6,tread=i)
        if i:
            m.ashlar('wall',(0,i*.1,z),(5,i*.2,.6))
        for s in (-1,1):
            block('capital',s*2.3,(i+1)*.2,z,.4,1,.6)
    m.ashlar('wall',(0,4,12),(5,8,8))
    for p in m.placements:
        if p.parameters.get('unit')=='voussoir' and p.parameters['course']%2:
            p.material = STONE_PALE
    info = ArchitectInfo('malaga-azuda','1.0.0','Málaga · Tide Gate')
    return compile_document(BuildDocument(info,BuildRequest(product='malaga-azuda',detail='concept'),m.placements))
