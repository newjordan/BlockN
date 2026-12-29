"""Erzfall: a mountain toll mint on a pair of descending ore launders."""
import trimesh

from .castle import Castle
from .grammar import Bounds, paved_below
from .historic import Voids, oriented_profile
from .schema import BuildRequest

RINGS = ((50, 14), (38, 18), (26, 22))


def fall(x):
    return 3 - (x+18)/4


def port(x):
    v = Voids(0)
    v.arch(0, 2, 0, 3, .55, f'escort:{x}', 'gate_arch')
    for s in (-1, 1):
        v.arch(5*s, 1.25, fall(x)-.65, fall(x)+.8, .4, f'ore:{x}:{s}', 'gate_arch')
    return v


def curtain(c, r, h, west=port):
    for s in (-1, 1):
        c.run('curtain_wall','x',0,s*r,2*r-2,0,h,2)
        c.run('inner_wall','z',0,s*r,2*r+2,0,h,2,west(-r) if s<0 else None)
        for t in (-1, 1):
            x,z = s*(r-5),t*(r-5)
            c.ring('mural_tower',x,z,4,1,0,h+4)
            c.drum('tower_deck',x,z,h+4,h+4.5,4)
            c.ring('parapet',x,z,4,.6,h+4.5,h+5.5)
            for j in range(12):
                c.ring('merlon',x,z,4,.6,h+5.5,h+6.5,arc=(j*.5236,j*.5236+.3))
            c.banner(x,z,h+4.5)
    c.battlement(-r-1,r+1,-r-1,r+1,h,1,1.2,.8)


def launder(c, s):
    z = 5*s
    for x in range(-56,-18,2):
        for k,offset,width,b,t in [('sole',0,1.8,-.25,0),('lip',-.8,.2,0,.7),('rim',.8,.2,0,.7)]:
            profile = [(u,fall(u)+dy) for u,dy in [(x,b),(x+2,b),(x+2,t),(x,t)]]
            c.mesh('bridge_leaf' if offset else 'light_sill',oriented_profile(profile,width,'x',0,z+offset),
                   chute=(s,x,k))
    for x in (-55,-52,-48,-44,-40,-36,-32,-28,-24,-21):
        c.run('buttress','z',z,x,2,0,fall(x)-.375,1)
        c.mesh('bridge_socket',oriented_profile([(-.5,fall(x)-.375),(.5,fall(x)-.375),(-.5,fall(x)-.125)],2,'x',x,z),
               chute=(s,x,'shoe'))


def stamps(c,s):
    z = 5*s
    c.run('plinth','x',-12,z,14,0,1,2)
    for j in range(6):
        x = -17+2*j
        for k,role,w,a,b in [('die','bridge_pin',1.3,1,1.35),('hammer','chamber_wedge',1,1.35,1.85+.35*(j%3)) ,
                             ('rod','bridge_leaf',.38,1.85+.35*(j%3),6.4)]:
            if b>a:
                c.member(role,x-w/2,x+w/2,a,b,z-w/2,z+w/2,press=(s,j,k))
        c.member('bridge_pin',x-.25,x+.25,4+j%3*.35,4.25+j%3*.35,min(z,z+s),max(z,z+s),press=(s,j,'lug'))
        c.member('bridge_pin',x-.18,x+.18,3.75,4+j%3*.35,z+s-.17,z+s+.17,press=(s,j,'cam'))
    for x in range(-18,-5,2):
        c.member('chamber_board',x-.25,x+.25,6,6.3,z-1.2,z+1.2)
        for offset in (-1,1):
            c.member('buttress',x-.25,x+.25,1,6,z+offset-.2,z+offset+.2)
    for offset in (-.35,.35):
        c.member('chamber_board',-18.25,-5.75,5.6,6,z+offset-.15,z+offset+.15)
    c.mesh('bridge_pin',trimesh.creation.cylinder(.22,14,segment=[(-19,3.75,z+s),(-5,3.75,z+s)]),shaft=s)


def hall(c):
    for s in (-1,1):
        v = Voids(0)
        for j in range(-6,7,3):
            v.arch(j,.75,2,4,.35,f'light:{s}:{j}','gate_arch')
        c.run('keep_wall','x',-12,s*9,14,0,6,2,v)
        c.run('keep_wall','x',-12,s*9.35,14,6,14.7,1.3)
        stamps(c,s)
    for i in range(14):
        c.arch_head('inner_wall','z',0,-18.5+i,1,8,6,.7,voussoir_role='chamber_wedge',casemate=i)
    c.run('gate_tower','z',0,-19.5,20,0,14.7,1,port(-19.5))
    east = Voids(0)
    east.arch(0,2,0,3,.55,'bullion','gate_arch')
    for j in (-5,0,5):
        east.arch(j,1,7,10,.5,f'clerestory:{j}','gate_arch')
    c.run('gate_tower','z',0,-4.5,20,0,14.7,1,east)
    c.slab('tower_deck',-20,-4,-10,10,14.7,15.2)
    c.battlement(-20,-4,-10,10,15.2,1,1,.7)


def treasury(c):
    for j in range(6):
        v = Voids(-9)
        for a in (-4,4):
            v.arch(a,3,-9,-4,.55,f'gorge:{j}:{a}','chamber_wedge')
        c.run('bridge_bed','x',4,j-2.5,16,-9,-.45,1,v)
    c.battlement(-4,12,-3,3,0,1,1,.6,faces='fb')
    for x in (-2,10):
        v = Voids(0)
        v.arch(0,1.6,0,3,.5,f'sentry:{x}','gate_arch')
        c.run('gate_tower','z',0,x,5,0,6,1,v)
        c.crenellate('merlon','z',-2.5,2.5,x,6,1)
    for s in (-1,1):
        c.run('plinth','z',0,-5 if s<0 else 13,18,-9,-1.2,2)
        v = Voids(0)
        if s<0:
            v.arch(0,1.8,0,3,.5,'pay','gate_arch')
        for y in (8,17,26):
            for a in (-6,-3,0,3,6):
                v.arch(a,.65,y,y+2,.35,f'vault:{s}:{a}:{y}','gate_arch')
        c.run('keep_wall','z',0,18+s*5.5,18,0,31,1,v)
        c.run('keep_wall','x',18,s*8.5,10,0,31,1)
        for j in range(4):
            c.arch_head('inner_wall','x',18,s*(1+2*j),2,5,4,.6,voussoir_role='chamber_wedge',strongroom=(s,j))
        c.banner(18,s*6,31.5)
    for y in (9.6,20,31):
        depth = 9 if y == 31 else 8
        c.slab('tower_deck',12 if y==31 else 13,24 if y==31 else 23,-depth,depth,y,y+.5)
    c.battlement(12,24,-9,9,31.5,1.2,1,.6)


def build_document():
    c = Castle(BuildRequest(product='norman-castle',detail='concept',seed=13,parameters={'variation':0}))
    # Split terrace: the ravine remains open under both spans.
    for a,b in [(-57,-4),(12,53)]:
        c.slab('motte',a,b,-53,53,-1.2,-.45,module=2)
        edge = a+1 if a<0 else b-1
        c.run('plinth','z',0,edge,100,-9,-1.2,2)
        for j in range(4):
            c.run('plinth','x',(a+b)/2,52-j*.2,b-a,-9+1.95*j,-7.05+1.95*j,2)
            c.run('plinth','x',(a+b)/2,-52+j*.2,b-a,-9+1.95*j,-7.05+1.95*j,2)
    for s in (-1,1):
        c.slab('motte',-4,12,31*s-22,31*s+22,-1.2,-.45,module=2)
        for r,_ in RINGS:
            c.run('plinth','x',0,s*r,2*r+2,-.45,0,2)
            if s < 0:
                for side in (-1,1):
                    c.run('plinth','z',side*(r+7)/2,-r,r-9,-.45,0,2)
            else:
                c.run('plinth','z',0,r,2*r-2,-.45,0,2)
            for t in (-1,1):
                c.drum('plinth',s*(r-5),t*(r-5),-.45,0,4)
    for r,h in RINGS:
        curtain(c,r,h)
    for s in (-1,1):
        launder(c,s)
    hall(c)
    treasury(c)
    for i,(a,b,w) in enumerate([(-56,-20,8),(-20,-4,10),(-4,12,3),(12,24,9)]):
        c.slab('wall_walk',a,b,-w,w,-.45,0,escort=i)
    return c.document({'typology':'Erzfall mountain mint','wards':RINGS})


def lanes():
    for x in range(-56,22):
        yield Bounds((x,0,-1),(x+1,2,1))
    for z in (-3,3):
        yield Bounds((-18,0,z-.6),(-6,2,z+.6))


def faults(boxes):
    road = [b for b in boxes if b.low[1]<2 and b.high[1]>=-1e-5 and b.low[2]<4 and b.high[2]>-4]
    for lane in lanes():
        if any(lane.intersects(b) for b in road) or not paved_below(lane,road):
            yield lane
