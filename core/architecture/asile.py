"""Notre-Dame de l'Asile — a fan chapel leading to two folded pilgrim stairs."""
from math import pi
from .fanvault import fan_courses
from .hortus import site
from .stone_routes import blocked


LEVELS = (0,-6,-12)


def asile(c):
    x,z = site(c)
    floor,cap = 'cloister_floor','pier_capital'

    def bed(tag,u,t,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z-t),(w,h,d),asile=tag)

    def piece(tag,u,t,y,w,d,h,role='bell_beam'):
        c.add(role,(x+u,c.b+y+h/2,z-t),(w,h,d),asile=tag)

    def place(role,m,**tags):
        m.apply_translation((x,0,z))
        c.mesh('cloister_rib' if role=='rib' else 'cloister_web',m,
               construction='ashlar stack',asile=role,unit=role,
               course=tags.get('ring',12),cell=('asile',tags['bay']),**tags)

    fan_courses(place,3,list(range(-36,1,6)),6,2.88,2.3,8,c.b+8,split_heel=True)
    for t in range(3,36,6):
        bed('deck',0,t,-.6,7,6,.6,floor)
        bed('cope',0,t,8.18,7,6,.36,cap)
        for s in (-1,1):
            c.window('clerestory_frame',x+3*s,c.b,z-t,5.35,6,.4,pi/2)
            bed('stall',2.28*s,t,0,.68,5,.5,cap)
            for j in range(5):
                piece('dossal',2.57*s,t-2+j,.5,.16,.96,1.65)
                piece('stud',2.46*s,t-2+j,1.8,.09,.22,.22,'bell')
    for s in (-1,1):
        for t in range(0,37,6):
            bed('shaft',3*s,t,0,.65,.65,5.35)
            bed('spring',3*s,t,5.35,.92,.92,.35,cap)
            bed('finial',3*s,t,8.54,.9,.9,.6)
            c.spire(x+3*s,c.b+9.14,z-t,1.2,4)
        for t in (6,18,30):
            c.arch('nave_arcade',x+2.85*s,c.b-20,z-t,12,19.4,1.3,.88,pi/2)
        for t in (0,12,24,36):
            bed('buttress',3*s,t,-20,2,1.6,19.4)
        bed('altar',1.84*s,32,0,1.35,1.9,1,cap)
        piece('rood',1.84*s,32,1,.14,.14,2.3,'bell')
        piece('cross',1.84*s,32,2.57,1.2,.14,.14,'bell')

    # Upper landing bridges over the lower entrance. The intermediate
    # landing doubles as the far transverse cloister between wings.
    bed('lower',0,39,-20,24,6,8,floor)
    bed('upper',0,39,-.6,24,6,.6,floor)
    bed('turn',0,57,-20,24,6,14,floor)
    for u in range(-9,12,6):
        for t in (36.5,41.5):
            c.arch('nave_arcade',x+u,c.b-12,z-t,6,11.4,.84,.56)
    for s in (-1,1):
        for i in range(30):
            for run,u,t in [(0,4,42.2+.4*i),(1,9,53.8-.4*i)]:
                y = -6*run-.2*(i+1)
                bed('step',s*u,t,-20,5,.4,20+y,'approach_step')
                for a in (-1,1):
                    bed('rail',s*u+2.31*a,t,y,.38,.4,.93,cap)
        # A six-metre walk separates two rows of sleeping recesses.
        bed('rock',24*s,48,-20,24,24,7.4)
        for y in LEVELS:
            for u in range(15,36,6):
                for t in range(39,60,6):
                    bed('gallery',s*u,t,y-.6,6,6,.6,floor)
                    if not y:
                        bed('roof',s*u,t,5.4,6,6,.6,cap)
                    for edge in ([u-3,u+3] if u==33 else [u-3]):
                        c.arch('nave_arcade',x+s*edge,c.b+y,z-t,6,5.4,.7,.45,pi/2,cusped=True)
                    if t in (39,57):
                        c.window('clerestory_frame',x+s*u,c.b+y,z-(36 if t==39 else 60),5.6,5.4,.4)
                    else:
                        for a in (-1,1):
                            p = s*u+1.56*a
                            bed('pallet',p,t,y,1.36,2.6,.44,cap)
                            piece('quilt',p,t,y+.44,1.36,2,.17)
                            piece('pillow',p,t+1,y+.44,1.14,.48,.29)
                for t in range(36,61,6):
                    c.arch('nave_arcade',x+s*u,c.b+y,z-t,6,5.4,.7,.45,cusped=True)
        for u in range(12,37,6):
            for t in (36,60):
                bed('spur',s*u,t,-20,1.35,1.65,26.5)
                c.spire(x+s*u,c.b+6.5,z-t,2,6)
        for t in (39,45,51,57):
            c.spire(x+33*s,c.b+6,z-t,6,12 if t in (39,57) else 7)


def routes():
    for i in range(79):
        yield 0,-.25-.5*i,0
    for s in (-1,1):
        for y,t in zip(LEVELS,(39,57,39)):
            for i in range(71):
                yield s*(.25+.5*i),-t,y
            for u in range(15,36,6):
                for i in range(36):
                    yield s*u,-39.25-.5*i,y
        for i in range(30):
            yield s*4,-42.2-.4*i,-.2*(i+1)
            yield s*9,-53.8+.4*i,-6-.2*(i+1)
        for i in range(6):
            for u,t,y in ((4,39,0),(9,39,-12),(4,54,-6),(9,54,-6)):
                yield s*u,-t-.25-.5*i,y


def faults(c,tri,samples=None):
    x,z = site(c)
    local = tri[tri[:,:,2].min(1)<z]-[x,c.b-20,z]
    # Partition the long wings before doing storey-level ray tests.
    groups = {}
    for u,v,y in routes() if samples is None else samples:
        groups.setdefault((u//6,v//6),[]).append((u,v,y+20))
    lo,hi = local.min(1),local.max(1)
    for (i,j),points in groups.items():
        mask = ((lo[:,0]<=6*i+6.001)&(hi[:,0]>=6*i-.001)&
                (lo[:,2]<=6*j+6.001)&(hi[:,2]>=6*j-.001))
        yield from blocked(local[mask],points)


def missing_ribs(blocks):
    present = {(p['bay'],p['side'],p['end'],p['rib'],p['flank'],p['ring'])
               for b in blocks if (p:=b.parameters).get('asile')=='rib'}
    from itertools import product
    return set(product(range(6),(-1,1),range(2),range(8),range(2),range(10)))-present
