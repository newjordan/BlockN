"""Hortus Salutis — dispensary bridge, four herb quadrangles and teaching theatre."""
from math import cos, sin, pi
import numpy as np
from .historic import sector_mesh
from .ribvault import web_courses
from .stone_routes import blocked
from .abbey import entrance


def site(c):
    x,z = entrance(c)
    return x,z-19.2


def hortus(c):
    x,z = site(c)
    floor,cap = 'cloister_floor','pier_capital'

    def bed(tag,u,t,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z-t),(w,h,d),hortus=tag)

    def piece(tag,u,t,y,w,d,h,color):
        c.add('bell_beam',(x+u,c.b+y+h/2,z-t),(w,h,d),hortus=tag)
        c.placements[-1].material = (*color,255)

    bay = arcade(c,x,z,bed,"hortus")
    oak,gold = (134,68,38),(224,169,72)
    for t in range(3,24,6):
        bed('bridge',0,t,-.6,6,6,.6,floor)
        bay(0,t,0)
        for s in (-1,1):
            c.arch('nave_arcade',x+s*2.65,c.b-12,z-t,6,11.4,.7,.55,pi/2)
            bed('sill',s*2.6,t,0,.8,6,.92,cap)
            for a in (-2,2):
                piece('upright',2.6*s,t+a,.92,.6,.15,2.6,oak)
            for j in range(4):
                h = .92+.65*j
                piece('shelf',2.6*s,t,h,.72,4,.1,oak)
                for i in range(8):
                    v = t-1.75+.5*i
                    piece('jar',2.6*s,v,h+.1,.36,.36,.39,[(43,120,123),(198,118,63),(235,217,170)][(i+j)%3])
                    piece('lid',2.6*s,v,h+.49,.26,.26,.12,gold)
    bed('abutment',0,23.6,-12,6,.8,11.4)

    for t,y in [(42,-3),(72,-6)]:
        for i in range(15):
            bed('step',0,t-17.8+.4*i,-12,6,.4,14.8+y-.2*i,'approach_step')
        bed('landing',0,t,-12,6,24,12+y,floor)
        for s in (-1,1):
            bed('garden',12*s,t,-12,18,24,12+y,floor)
            for i in range(3):
                for j in range(4):
                    if i!=1 or j in (0,3):
                        bay(s*(6+6*i),t-9+6*j,y)
            for a in (-1,1):
                for b in (-1,1):
                    u,v = 12*s+1.56*a,t+3*b
                    bed('curb',u,v,y,2.32,5,.5,cap)
                    for row in (-1,1):
                        piece('soil',u+.525*row,v,y+.5,1.05,4.8,.12,(92,58,40))
                    for i in range(4):
                        for j in range(10):
                            p,q = u-.75+.5*i,v-2.16+.48*j
                            h = .32+.09*((i+2*j)%3)
                            piece('sage',p,q,y+.62,.4,.39,h,(78+15*a,126+16*b,66))
                            piece('bloom',p,q,y+.62+h,.19,.19,.17,gold if a==b else (153,106,186))
            # Recovery couches face the open garth.
            for j in range(6):
                v = t-7.5+j*3
                bed('cot',s*19.6,v,y,1.18,2.36,.57,cap)
                piece('linen',s*19.6,v,y+.57,1.14,2.32,.22,(244,230,196))
                piece('bolster',s*19.6,v+.85,y+.79,1,.5,.24,(179,82,53))

    bed('theatre',0,94,-12,20,20,6,floor)
    bed('pedestal',0,94,-6,.82,1.6,.92)
    bed('table',0,94,-5.08,1.3,2.6,.21,cap)
    # Octagonal courses retain flat facets, even across the smaller light well.
    def wedge(tag,i,r,R,y,h,dr=0):
        a = (i-.5)*pi/4
        m = sector_mesh(x,z-94,r,R,a,a+pi/4,c.b+y,c.b+y+h,r+dr,R+dr,segments=1)
        # Split the chord, not the angle: every block stays on the octagon.
        ends = m.vertices.reshape(2,2,2,3)
        for j in range(16):
            part = m.copy()
            f = np.array([j,j+1])[None,:,None,None]/16
            part.vertices = ((1-f)*ends[:,:1]+f*ends[:,1:]).reshape(-1,3)
            c.mesh('cloister_web',part,hortus=tag,construction='ashlar stack',course=tag[1],unit='web')
            c.placements[-1].material = (58,107,109,255) if tag[0]=='hood' else (202,175,136,255)

    for i in range(8):
        a = i*pi/4
        for r,y,h in [(9,-6,11),(3,16,5)]:
            w = 2*r*sin(pi/8)
            d = r*cos(pi/8)
            c.arch('nave_arcade',x+d*cos(a),c.b+y,z-94+d*sin(a),w,h,.78,.38,pi/2-a,cusped=True)
            u,v = r*cos(a-pi/8),94-r*sin(a-pi/8)
            bed('buttress',u,v,y,1,1,h)
            c.spire(x+u,c.b+y+h,z-v,1.35,6 if r==9 else 3,'pinnacle')
        if i not in (2,6):
            for j in range(5):
                for k in range(j+1):
                    wedge(('bench',j,k),i,3+j,4+j,-6+.44*k,.44)
        for j in range(16):
            wedge(('hood',j),i,8.5-.375*j,9.5-.375*j,5+j*11/16,11/16,-.375)
        for j in range(8):
            wedge(('crown',j),i,2.5-.3*j,3.5-.3*j,21+.75*j,.75,-.3)
    c.spire(x,c.b+27,z-94,2.2,6,'pinnacle')


def routes():
    for t in np.arange(.2,24,.4):
        yield 0,-t,0
    for t,y in [(42,-3),(72,-6)]:
        for i in range(15):
            yield 0,-t+17.8-.4*i,y+2.8-.2*i
        for v in np.arange(-11.8,12,.4):
            yield 0,-t-v,y
        for v in (-9,9):
            for u in np.arange(-18,18.1,.5):
                yield u,-t-v,y
        for u in (-18,-12,-6,6,12,18):
            for v in np.arange(-9,9.1,.5):
                yield u,-t-v,y
    for t in np.arange(84.2,92,.4):
        yield 0,-t,-6
    for a in np.arange(0,2*pi,.05):
        yield 2*cos(a),-94+2*sin(a),-6


def faults(c,tri,samples=None):
    x,z = site(c)
    local = tri[tri[:,:,2].min(1)<z]-[x,c.b-12,z]
    yield from blocked(local,((u,v,y+12) for u,v,y in (routes() if samples is None else samples)))


def arcade(c,x,z,bed,register):
    from .cathedral import pointed_arc
    floor,cap = "cloister_floor","pier_capital"
    # Deduplicate common boundary orders and corner bundles within each walk.
    edges,posts = set(),set()
    arc = pointed_arc(3,4,10)

    def bay(u,t,y):
        for a in (-3,3):
            for i,j,r in [(u+a,t,pi/2),(u,t+a,0)]:
                if (i,j,r,y) not in edges:
                    edges.add((i,j,r,y))
                    c.arch('nave_arcade',x+i,c.b+y,z-j,6,8,.6,.37,r,cusped=True)
            for b in (-3,3):
                i,j = u+a,t+b
                if (i,j,y) not in posts:
                    posts.add((i,j,y))
                    bed('shaft',i,j,y,.85,.85,3.6)
                    bed('leaf',i,j,y+3.6,1.12,1.12,.4,cap)
        profile = [(1+p/3,c.b+y+4+q) for p,q in arc[:11]]
        for k,m in web_courses(profile,3,z-t-3,z-t+3,.26):
            c.mesh('cloister_web',m.apply_translation((x+u,0,0)),**{register: 'web'},
                   construction='ashlar stack',course=k,unit='web')
        for a in (-1,1):
            c.rib('cloister_rib',[(x+u+p,c.b+y+4+q,z-t+a*p) for p,q in arc],.19,
                  **{register: ('rib',u,t,a)})
        bed('boss',u,t,y+7.65,.72,.72,.61,'vault_boss')
        bed('cope',u,t,y+8.26,6,6,.38,floor)
        c.spire(x+u,c.b+y+8.64,z-t,6,7 if not u else 4)

    return bay
