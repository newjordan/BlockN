"""Dar al-Attar: five rose parterres and a canal-spanning perfume bourse."""
from collections import Counter
from math import cos, sin, tau, tan
from . import waraq
from .dyeworks import inlet
from .historic import sector_mesh
from .waraq import X, RISE, origin, JADE, OCHRE, IRON

COPPER = (196, 92, 47, 255)
GOLD = (249, 192, 63, 255)
ROSE = (203, 39, 85, 255)
GREEN = (57, 106, 63, 255)


def compose(m):
    z, f = origin(m), m.y_f+RISE

    def lay(tag,x,y,v,w,h,d,color=None):
        start = len(m.placements)
        m.ashlar('wall',(x,f+y+h/2,z+v),(w,h,d),part=tag)
        if color:
            for p in m.placements[start:]:
                p.material = color

    def wedge(tag,index,x,v,j,n,y,h,r,R,shift,color):
        mesh = sector_mesh(x,z+v,r,R,tau*j/n,tau*(j+1)/n,f+y,f+y+h,r+shift,R+shift)
        m.mesh('finial',mesh,part=tag,attar=index)
        m.placements[-1].material = color

    lay('entry_mat',X-3,-.4,4,4,.4,2)
    lay('court',X+25.5,-.5,24,61,.5,38)
    lay('quay',X+69,-.5,24,10,.5,38)
    for j in range(19):
        for x,w in [(5,20),(25,20),(45,20),(69.5,9)]:
            lay('foundation',X+x,-RISE,6+2*j,w,RISE-.5,.9)
    inlet(m,z,f,lay,'attar.feed')
    for i in range(5):
        v,y = 12+6*i,5-i
        lay('terrace',X+3,0,v,12,y,6)
        lay('rill',X,y,v,.8,.16,6,JADE)
        for s in (-1,1):
            lay('lip',X+s*.5,y,v,.2,.38,6,OCHRE)
            lay('bed',X+4.8,y,v+1.65*s,8,.42,1.65,GREEN)
            for j in range(12):
                x = X+1.2+.65*j
                lay('bloom',x,y+.42,v+1.65*s,.54,.36,.58,ROSE if j%3 else GOLD)
        for j in range(5*y):
            lay('tread',X+9.15+.3*j,0,v,.3,y-.2*j,1.6)
    # Two orders of polychrome arches and a continuous barrel above the stills.
    for i in range(8):
        x = X+19+4*i
        for s in (-1,1):
            v = 24+s*6
            lay('pier',x,0,v,.88,9,.88)
            for k in range(2):
                h = 3+3*k
                lay('abacus',x,h-.3,v,1.1,.3,1.1,GOLD)
                if i:
                    m.ring('gallery_arch','x',x-2,z+v,1.55,f+h,.45,
                           f'attar.still.{i}.{s}.{k}',.7,.88,'still')
            if not i:
                continue
            v = 24+3.5*s
            lay('hearth',x-2,0,v,2,.82,2,IRON)
            for j in range(16):
                for k,(y,h,r,dr) in enumerate([(.82,1,.88,0),(1.82,.66,.88,-.68),(2.48,.38,.2,0)]):
                    wedge('retort',(i,s,j,k),x-2,v,j,16,y,h,r-.1,r,dr,COPPER if k!=2 else GOLD)
                wedge('receiver',(i,s,j),x-.48,v,j,16,0,1,.32,.43,0,JADE)
            lay('swan_neck',x-1.24,2.86,v,1.72,.16,.2,GOLD)
            lay('condenser',x-.48,.8,v,.16,2.06,.16,COPPER)
    for s in (-1,1):
        lay('cornice',X+33,9,24+s*6,28.88,.5,1,JADE)
    for j in range(56):
        m.ring('gallery_arch','z',z+24,X+19.25+.5*j,5.55,f+9.5,.45,
               f'attar.vault.{j}',0,.5,'still')

    # Water below the bridge stays at the upper pound level between shut gates.
    cx = X+60
    for a,b,y in [(5,9,-6),(9,39,-5.2),(39,43,-5.2)]:
        lay('water',cx,-RISE,(a+b)/2,8,RISE+y,b-a,JADE)
    for s in (-1,1):
        lay('bank',cx+s*4.5,-RISE,24,1,RISE-.5,38)
        for v in (9,39):
            lay('lock_leaf',cx+s*2,-RISE,v,4,6.48,.4,IRON)
            for j in range(4):
                lay('strap',cx+s*2,-5.8+j*1.7,v,4,.24,.54,GOLD)
            x = cx+7*s
            lay('tower',x,0,v,5,13,5)
            for k in range(4):
                lay('corbel',x,13+.3*k,v,5+.32*k,.3,5+.32*k,JADE if k%2 else GOLD)
            for a in range(-2,3):
                for b in range(-2,3):
                    if max(abs(a),abs(b))==2 and not (a+b)%2:
                        lay('merlon',x+1.2*a,14.2,v+1.2*b,.94,1.2,.94)
    lay('bridge',cx,-.5,24,8,.5,24)
    for j in range(48):
        m.ring('gallery_arch','x',cx,z+12.25+.5*j,4,f-5,.5,f'attar.lock.{j}',0,.5,'lock')
    # Octagram inscribed beneath a stagger-bond turquoise shell.
    half = 10*tan(tau/32)
    for i in range(16):
        start = len(m.placements)
        lay('column',cx+half,0,14,1,6,1)
        lay('impost',cx+half,6,14,1.06,.4,1.06,GOLD)
        m.ring('gallery_arch','x',cx,z+14,half-.5,f+6.4,.5,f'attar.door.{i}',2.6-half,1,'court')
        m.turn_by(start,tau*i/16,cx,z+24)
    for i in range(8):
        start = len(m.placements)
        m.ring('gallery_arch','x',cx,z+24-10*sin(tau/16),10*cos(tau/16)-.6,
               f+10,.6,f'attar.star.{i}',0,.62,'star')
        lay('counter',cx,0,18,2.6,1,1,JADE)
        for j in range(5):
            x = cx-1+.5*j
            lay('flask',x,1,18,.34,.45,.34,ROSE if j%2 else COPPER)
            lay('stopper',x,1.45,18,.15,.19,.15,GOLD)
        m.turn_by(start,tau*(i+.5)/8,cx,z+24)
    for j in range(128):
        for k in range(4):
            wedge('belt',(j,k),cx,24,j+.5*(k%2),128,9+k/4,.25,9.25,10.8,0,GOLD if k%2 else IRON)
        for k in range(32):
            a,b = k*.045,(k+1)*.045
            r = 10*cos(a)
            wedge('shell',(j,k),cx,24,j+.5*(k%2),128,10+10*sin(a),10*(sin(b)-sin(a)),
                  r,r+.7,10*cos(b)-r,GOLD if (j+k)%16<2 or (j-k)%16<2 else JADE)
        wedge('eye',j,cx,24,j,128,10+10*sin(1.44),.58,1.26,2.12,0,GOLD)


def intact(members):
    c = Counter()
    for p in members:
        t = p.parameters
        if t.get('keystone'):
            c[t['opening_id']] += 1
        if 'attar' in t:
            c[t['part'],t['attar']] += 1
        if t.get('part') in ('lock_leaf','swan_neck','condenser'):
            c[t['part']] += 1
    keys = ['attar.feed']+[f'attar.{tag}.{i}' for tag,n in [('vault',56),('lock',48),('door',16),('star',8)] for i in range(n)]
    keys += [f'attar.still.{i}.{s}.{k}' for i in range(1,8) for s in (-1,1) for k in range(2)]
    return (all(c[key]==1 for key in keys) and c['lock_leaf']==152 and c['swan_neck']==28 and c['condenser']==42 and
            all(c['eye',j]==1 for j in range(128)) and
            all(c[tag,(j,k)]==1 for j in range(128) for tag,n in [('belt',4),('shell',32)] for k in range(n)) and
            all(c['receiver',(i,s,j)]==1 and all(c['retort',(i,s,j,k)]==1 for k in range(3))
                for i in range(1,8) for s in (-1,1) for j in range(16)))


def lanes():
    for a,b,c,d in [(-4,-3,3,6),(-4,18,5.4,6.6),(17,18,6,40),(17,73,23.5,24.5),(59.5,60.5,12,36)]:
        yield a,b,0,c,d,2.1
    yield -.38,.38,5.56,1.95,9,.2
    for i in range(5):
        v,y = 12+6*i,5-i
        yield -.38,.38,y+.16,v-3,v+3,.2
        yield 1,9,y,v-.5,v+.5,2.1
        for j in range(5*y):
            yield 9+.3*j,9.3+.3*j,y-.2*j,v-.5,v+.5,2.1
        yield 9+1.5*y,18,0,v-.5,v+.5,2.1
    yield 58,62,-5.2,10,38,2.1


def faults(m,boxes):
    return waraq.faults(m,boxes,lanes)
