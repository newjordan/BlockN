"""An imagined Latin Gothic cathedral cemetery at Acre, cut into the coastal rock."""
from dataclasses import replace
from math import cos, sin, tan, pi
from core.architectural_geometry import extrude_profile
from .schema import ArchitectInfo
from .cathedral import BuildDocument, BuildRequest, Cathedral
from .compiler import compile_document
from .stone_routes import blocked

BAY = pi/6
STEP = BAY/12


def polar(r,a):
    return r*sin(a), r*cos(a)


def descent():
    for i in range(144):
        yield i, (6.5+i)*STEP, min(120,max(0,131-i))*.1


def route():
    for i,a,y in descent():
        for r in (17.6,18.5,19.4):
            yield *polar(r,a),y+1
    for i in range(48):
        yield *polar(27-.18*i,BAY),13
    for i in range(78):
        yield 0,18.5-i*.2,1


def faults(tri):
    yield from blocked(tri,route())


def build():
    c = Cathedral(BuildRequest(product='acre-charnel',detail='concept'))

    def wedge(role,k,r,R,y,h,round_bed=False,**tags):
        if R-r>3:
            mid = (r+R)/2
            wedge(role,k,r,mid,y,h,round_bed,**tags)
            wedge(role,k,mid,R,y,h,round_bed,**tags)
            return
        def point(d,j):
            # Equal-angle joints; the chapel roofs meet straight arcade chords.
            if d == 1.5 and not round_bed:
                return polar(d/max(abs(sin(j*STEP)),abs(cos(j*STEP))),j*STEP)
            if not round_bed and d != 16.6:
                d /= cos(((j+6)%12-6)*STEP)
            return polar(d,j*STEP)
        poly = [point(r,k),point(R,k),point(R,k+1),point(r,k+1)]
        m = extrude_profile(poly,h)
        m.apply_transform([[1,0,0,0],[0,0,-1,y+h/2],[0,1,0,0],[0,0,0,1]])
        c.mesh(role,m,**tags)

    # Climbable bank: each radial retaining course terminates at its own tread.
    for i,a,y in descent():
        k = i+6
        for j in range(1+int(round(y*10))//6):
            base = -1+j*.6
            wedge('transept',k,16.6,20,base,.6,True)
        # Last bed takes up the residual rise below the paving.
        base = -.4+(int(round(y*10))//6)*.6
        wedge('floor',k,16.6,20,base,y-base,True,tread=i)
        if i not in range(3,9):
            wedge('pier_capital',k,19.85,20,y,.95,True)
        if i < 132:
            wedge('pier_capital',k,16.6,16.82,y,.95,True)
    for j in range(8):
        x,z = polar(20.45+j,BAY)
        c.plate('floor',[(-1.65,0),(1.65,0),(1.65,.5),(-1.65,.5)],1,x,11.5,z,BAY)
        if j%3==1:
            c.stack_member('transept',x,-1,z,2,2,12.5)

    c.ashlar('floor',(0,-.5,0),(3,1,3))
    for k in range(144):
        for r,R in ((1.5,6),(6,11),(11,16)):
            wedge('floor',k,r,R,-1,1)
        for j,(r,R,y) in enumerate(((11,13.5,14),(13.5,16,14),(6,8.5,19),(8.5,11,19),(5.5,6.5,26),(5.5,6.5,33))):
            wedge('vault_web',k,r,R,y,.55,belt=(j,k))
        # Change from polygonal nave to circular cut in the bedrock.
        wedge('floor',k,16,16.6,-1,1)

    for b in range(12):
        a = b*BAY
        for r,levels in [(16,[(0,7),(7,14)]),(11,[(0,7),(7,14),(14.55,19)]),
                         (6,[(0,7),(7,14),(14,19),(19.55,26),(26.55,33)])]:
            w = 2*r*tan(BAY/2)
            x,z = polar(r,a)
            u,v = polar(r/cos(BAY/2),a+BAY/2)
            for y,top in levels:
                glass = (r==16 and (b!=0 or y>0)) or (r==11 and y>14) or (r==6 and 14<=y<26)
                c.window('clerestory_frame' if glass else 'nave_arcade',x,y,z,w,top-y,.66,a,glazed=glass)
                if r==6 and y>26:
                    for s in (-1,1):
                        c.arch('rose_tracery',x+s*.7*cos(a),y,z-s*.7*sin(a),1.4,4.6,.36,.15,a,cusped=True)
            height = levels[-1][1]+.55
            c.stack_member('transept',u,0,v,.98,.98,height,'CYLINDER')
            for y,_ in levels:
                c.stack_member('pier_capital',u,y,v,1.24,1.24,.32,'CYLINDER')
            c.spire(u,height,v,1.24,4 if r>6 else 6,'pinnacle')
            if r==6:
                # Inclined stone blades leave the sky visible between them.
                c.plate('vault_rib',[(5.55,0),(6.45,0),(.58,13),(0,13)],.52,0,height,0,a-pi/2)
        # Radial transverse arches carry the annular terrace joints.
        t = a+BAY/2
        for radius,y,top in ((8.8,7,14),(14,7,14),(8.8,14.55,19)):
            x,z = polar(radius,t)
            c.window('nave_arcade',x,y,z,5.18,top-y,.6,t-pi/2,glazed=False)
        for radius,y,top in ((13.5,7,14),(8.5,14.55,19)):
            x,z = polar(radius,a)
            c.window('nave_arcade',x,y,z,2*radius*tan(BAY/2),top-y,.48,a,glazed=False)
        # Paired radial family screens with recessed burial shelves in both aisles.
        t = a+BAY/2
        for radius in (8.8,14):
            x,z = polar(radius,t)
            c.window('nave_arcade',x,0,z,5.18,7,.5,t-pi/2,glazed=False)
            for j in range(5):
                c.plate('pier_capital',[(-1.65,0),(1.65,0),(1.65,.16),(-1.65,.16)],1.45,x,j*.72,z,t-pi/2)
                for s in (-1,1):
                    c.plate('transept',[(-.14,0),(.14,0),(.14,.56),(-.14,.56)],1.45,
                            x+s*1.51*sin(t),j*.72+.16,z+s*1.51*cos(t),t-pi/2)
    c.spire(0,46.55,0,1.45,4,'pinnacle')
    c.ashlar('pier_capital',(0,.6,0),(2,1.2,3))
    c.ashlar('vault_boss',(0,1.36,0),(2.35,.32,3.35))
    architect = ArchitectInfo('acre-charnel','1.0.0','Acre · Lantern of the Dead')
    placed = [replace(p,position=(x,y+1,z)) for p in c.placements for x,y,z in [p.position]]
    return compile_document(BuildDocument(architect,c.request,placed))
