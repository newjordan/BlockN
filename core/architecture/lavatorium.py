"""Fontaine — octagonal frater well above three falling wash courts."""
from math import sin, cos, pi, tan
import numpy as np
from .abbey import entrance
from .galilee import barrel, WEST
from .historic import sector_mesh
from .stone_routes import blocked


def site(c):
    x,z = entrance(c)
    return x,z-45.2


def fountain(c):
    x,z = site(c)
    gold = 'pier_capital'

    def bed(tag,u,v,y,w,d,h,role='cloister_pier'):
        c.ashlar(role,(x+u,c.b+y+h/2,z+v),(w,h,d),lavatorium=tag)

    # Bearing arches below two flumes; diagonal ribs tie each pair of parapets.
    barrel(c,x,z+10-WEST,16,c.b+3.5,2.5,2.6)
    bed('deck',0,18,-.6,5,16,.6,'floor')
    for s in (-1,1):
        for j in range(5):
            v = 10+4*j
            bed('stilt',1.8*s,v,-8,1.4,1,7.4)
            bed('shaft',2.25*s,v,0,.5,.5,3.5)
            if j==4:
                break
            c.window('cloister_portal',x+1.8*s,c.b-8,z+v+2,4,7.4,1.4,pi/2,glazed=False)
            c.arch('cloister_portal',x+2.25*s,c.b,z+v+2,4,3.5,.5,.23,pi/2)
            c.rib('vault_rib',[(x+s*2*t,c.b+3.45+1.9*(1-t*t),z+v+2+2*t)
                               for t in np.linspace(-1,1,17)],.14,lavatorium=('cross',s,j))
        bed('flume',s*1.66,18,0,.68,16,.7)
        bed('water',s*1.66,18,.7,.4,16,.1,'chapter_slate')
        for a in (-1,1):
            bed('lip',s*1.66+.27*a,18,.7,.14,16,.25,gold)

    # Mitred beds follow straight facet chords, including the sloping roof.
    for i in range(8):
        a = i*pi/4
        def band(tag,r,R,y,h,role,fall=0):
            m = sector_mesh(x,z,r/cos(pi/8),R/cos(pi/8),a-pi/8,a+pi/8,c.b+y,c.b+y+h,segments=1)
            m.vertices[[0,2,4,6],1] -= fall
            n = 2+int(R)
            for j in range(n):
                block = m.copy()
                for k in (0,1,4,5):
                    p,q = m.vertices[[k,k+2]]
                    block.vertices[[k,k+2]] = [p+(q-p)*f/n for f in (j,j+1)]
                c.mesh(role,block,lavatorium=tag,facet=i,unit='wedge',construction='ashlar stack')
        for k in range(16):
            band('wall',9,10,-8+k*.5,.5,'transept')
        for k in range(10):
            for r in range(9):
                band('undercroft',max(.08,r),r+1,-8+k*.752,.752,'transept')
        for k in range(9):
            band('walk',max(.06,k),k+1,-.48,.48,'floor')
        for k in range(3):
            band('pool',2.25,2.65,k*.32,.32,gold)
        for k in range(6):
            band('shaft',.08,.6,k*.5,.5,'cloister_spur')
        band('mirror',.6,1.4,.7,.1,'chapter_slate')
        band('mirror',1.4,2.25,.7,.1,'chapter_slate')
        band('bowl',.28,1.42,2.7,.28,gold)
        band('crown',1.18,1.42,2.98,.24,gold)
        c.rib('ridge',[(x+cos(a)*(.54+1.5*t),c.b+2.83+.2*t-2.23*t*t,z+sin(a)*(.54+1.5*t))
                       for t in np.linspace(0,1,10)],.062,lavatorium=('jet',i))
        for r,y in [(6,7),(9.7,7),(6,12)]:
            u,v = x+r*cos(a),z+r*sin(a)
            c.arch('nave_arcade',u,c.b+y-(7 if y==7 else 5),v,2*r*tan(pi/8),
                   7 if y==7 else 5,.55,.36,pi/2-a,cusped=True)
            b = a+pi/8
            U,V = r*cos(b)/cos(pi/8),r*sin(b)/cos(pi/8)
            bed('pier',U,V,y-(7 if y==7 else 5),.75,.75,7 if y==7 else 5)
            bed('abacus',U,V,y-.4,1,1,.4,gold)
            if y==12 or r>9:
                c.spire(x+U,c.b+y,z+V,1,5,'pinnacle')
        for k in range(8):
            band('skirt',6+k*.5,6.5+k*.5,10-.375*k,.32,'chapter_slate',.375)
        for k in range(16):
            band('hood',.8+k*.325,1.125+k*.325,19-.4375*k,.34,'nave_roof',.4375)
        b = a+pi/8
        c.rib('vault_rib',[(x+r*cos(b)/cos(pi/8),c.b+12+(6-r)*7/5.2,z+r*sin(b)/cos(pi/8))
                           for r in np.linspace(.8,6,17)],.19,lavatorium=('hip',i))
        band('eye',.68,1,19,.55,gold)
    c.spire(x,c.b+3,z,1,4,'pinnacle')

    for j in range(3):
        v,y = -10-12*j,-2*(j+1)
        bed('bank',0,v-6,-8,8,12,8+y)
        bed('poolbed',0,v-8,y,3.6,8,.28)
        bed('wash',0,v-8,y+.28,3,7.4,.32,'chapter_slate')
        for k in range(10):
            bed('cascade',0,v-.2-.4*k,y,2,.4,2.5-.2*k,'chapter_slate')
        for s in (-1,1):
            for k in range(9):
                bed('step',2.9*s,v-.2-.4*k,y,2.2,.4,1.8-.2*k,'approach_step')
            bed('rim',1.65*s,v-8,y+.28,.3,8,.52,gold)
            for end in (4.15,11.85):
                bed('stop',1.04*s,v-end,y+.28,.92,.3,.52,gold)
            for k in range(3):
                w = v-2-4*k
                bed('rail',3.85*s,w,y,.3,4,3 if not k else 1)
                c.arch('cloister_portal',x+3.85*s,c.b+y,z+w,4,6,.5,.34,pi/2)
                bed('post',3.85*s,w-2,y,.68,.68,6)
                bed('cornice',3.85*s,w,y+6,.68,4,.36,gold)
                for f in (-1,1):
                    bed('merlon',3.85*s,w+f,y+6.36,.62,1,.8)
            for k in range(6):
                bed('board',s*2.04,v-5-k,y,.46,.82,.74,'cloister_spur')


def routes():
    for v in np.arange(26,4,-.2):
        yield 0,v,0
    for r in (4,8):
        for a in np.linspace(0,2*pi,180,endpoint=False):
            yield r*cos(a),r*sin(a),0
    for s in (-1,1):
        for u in np.arange(.1,3,.2):
            yield s*u,-4,0
        for v in np.arange(-4.1,-46,-.2):
            yield 2.9*s,v,-.2*sum(min(10,max(0,int((-v-10-12*j)/.4)+1))
                                  if v<-10-12*j-.01 else 0 for j in range(3))


def faults(c,tri,samples=None):
    x,z = site(c)
    local = tri[tri[:,:,2].min(1)<z+27]-[x,c.b-8,z]
    yield from blocked(local,((u,v,y+8) for u,v,y in (routes() if samples is None else samples)))
