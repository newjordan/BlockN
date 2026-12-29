"""Osaka Yuka — conjectural Bunraku house and reversible narrator platform, Y up."""
import numpy as np
from .chichibu import roundwood, spin
from .garan import place
from .gion_ogi import box_gallery
from .kigumi import block, mitesaki, sori
from .woolhall import cut_stock


CENTER = np.array([13.,0.,0.])
ANGLES = np.arange(16)*np.pi/8


def carriage():
    """Two shouldered cheeks draw down on the sleeper with opposing underkeys."""
    yield 'sleeper',cut_stock([-.72,-.56,-.38,.38,.56,.72],[.35,.62],[-.4,-.23,.23,.4],
                              lambda i,j,k:not (i%2 and k==1))
    def taper(m,s):
        x,y,z = m.vertices.T
        mask = np.isclose(y,.23)
        y[mask] += s*z[mask]*.06
        return m
    for s in (-1,1):
        x = .47*s
        cheek = cut_stock([x-.12,x-.09,x-.05,x+.05,x+.09,x+.12],[.1,.23,.35,.62,1.1,1.3,1.5],
                          [-.34,-.23,-.1,.1,.23,.34],lambda i,j,k:
                          (j>=3 or 1<=i<=3 and 1<=k<=3) and not (j==4 and k==2 or j==1 and i==2))
        yield 'cheek',taper(cheek,s)
        yield 'key',taper(block(x-.05,x+.05,.23,.35,-.46,.46),s)
    yield 'pin',block(-.68,.68,1.1,1.3,-.1,.1)
    roller = roundwood(.4,.54,0,-.27,0,.144)
    roller.vertices[:,[0,1]] = roller.vertices[:,[1,0]]*[1,-1]
    yield 'roller',roller.apply_translation([0,1.2,0])


def machinery():
    yield 'plinth',roundwood(4.3,.1,13,0,0)
    yield 'pivot',roundwood(.32,1.75,13,.1,0)
    for a in ANGLES:
        for z in (-.32,.32):
            yield 'foot',block(2.94,3.46,.1,.35,z-.06,z+.06).apply_transform(spin(a)).apply_translation(CENTER)
        for role,m in carriage():
            yield role,m.apply_translation([3.2,0,0]).apply_transform(spin(a)).apply_translation(CENTER)
    yield 'track',roundwood(3.54,.14,13,1.6,0,2.86)
    yield 'turntable',roundwood(4.25,.24,13,1.74,0,.33)
    for i in range(-20,21):
        w = np.sqrt(4.25**2-(abs(i)*.2+.1)**2)
        yield 'deck',block(13-w,13+w,1.98,2.08,i*.2-.099,i*.2+.099)
    for i in range(-14,15):
        yield 'screen',block(13+.24*i-.12,13+.24*i+.12,2.08,5.8,-.1,.1)
        yield 'rib',block(13+.24*i-.02,13+.24*i+.02,2.08,5.8,-.14,.14)
    for s in (-1,1):
        for x in (11.7,14.3):
            yield 'mat',block(x-.95,x+.95,2.08,2.25,s*1.3-.75,s*1.3+.75)
            for d in (-1,1):
                yield 'leg',block(x+.57*d-.06,x+.57*d+.06,2.08,2.86,s*2.4-.26,s*2.4+.26)
            yield 'lectern',block(x-.79,x+.79,2.86,3,s*2.4-.36,s*2.4+.36)


def members():
    yield from machinery()
    yield from place(box_gallery(24,7,2),0,-28)
    for s in (-1,1):
        for x in range(-20,21,4):
            z = 18*s
            yield 'ishi',block(x-.72,x+.72,0,.44,z-.72,z+.72)
            yield 'pillar',roundwood(.48,13.76,x,.44,z)
            yield from mitesaki(x,14.2,z,s)
        yield 'purlin',block(-22,22,15.7,16,z-.35,z+.35)
        for z in range(-14,15,4):
            yield 'pillar',roundwood(.45,15.7,s*20,0,z)
        yield 'purlin',block(s*20-.32,s*20+.32,15.7,16,-17.65,17.65)
        for j in range(15):
            z,y = -20+j,.25*(15-j)
            yield 'bank',block(s*9-8,s*9+8,0,y,z,z+1)
            for k in range(-7,8):
                x = s*9+k
                yield 'seat',block(x-.45,x+.45,y,y+.24,z+.12,z+.82)
    for x in range(-20,21,2):
        yield 'tie',block(x-.15,x+.15,14.65,15.7,-18,18)
        for z in range(-18,19,2):
            if x==20:
                continue
            yield 'rail',block(x+.15,x+1.85,14.75,15.58,z-.14,z+.14)
            if z<18:
                yield 'coffer',block(x+.15,x+1.85,15.44,15.58,z+.14,z+1.86)
                yield 'boss',roundwood(.41,.18,x+1,15.26,z+1)
    for x in range(-16,17,4):
        if abs(x)<=6:
            yield 'king',block(x-.2,x+.2,15.7,24,-.2,.2)
        for z in (-12,-6,0,6,12):
            yield 'cord',roundwood(.03,1.65,x,13,z)
            yield 'lamp',roundwood(.44,1.32,x,11.68,z)
    yield from sori(26,22,21.9,8,16,rows=26)
    yield 'ridge',block(-4.4,4.4,24,24.7,-.36,.36)
    for j in range(84):
        z = -1+j*.2
        yield 'stage',block(-17,8,0,2,z,z+.199)
    for z in (1,4,7):
        yield 'masking',block(-17,8,2,3+.24*z,z,z+.16)
    for j in range(105):
        x = -17+.24*j
        yield ('red','indigo','gold')[j//5%3],block(x,x+.24,2,13,12,12.22)
