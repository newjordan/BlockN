"""python -m scripts.hardanger_opera_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hardanger_opera import members
from .inuyama_dolls_plates import animate
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def build(path):
    groups = []
    def stream():
        for i,(role,m) in enumerate(members()):
            if role=='axle':
                start,pivot = i,m.bounds.mean(0)
            if role=="socket" and (not groups or groups[-1][0]!=start):
                groups.append((start,i-start,pivot,None))
            yield role,m
    export(path,stream)
    animate(path,groups,swing=.53)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(axle='ac592c',spar='16857d',gold='f5ae33',ballast='92341d',reflector='efc174',
                  socket='b7431e',journal='773812',trenail='ffbc16',mast='a64923',face='884327',
                  light='ffcc66',tar='27313a',slate='445564',dragon='bb431d',bench='b64226')
    path = OUT/'hardanger_opera.glb'
    if '--reload' not in sys.argv:
        build(path)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.52,.46,-1],[0,14,0],142,None),
             ('interior',[.28,.34,-1],[0,8,-2],29,None),
             ('section',[.06,.02,-1],[0,19,0],43,None),
             ('joinery',[1,.6,-1],[5.5,11,-4],6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<9)&~np.isin(roles,["rib","tar","slate","light","mullion"])&(y<16)&(z>-8)&(z<12)
        if i==2:
            return (abs(x)<15)&(z>-6.6)&(z<1)
        if i==3:
            keep = (x>2)&(x<8)&(abs(z+4)<4)&np.isin(roles,['axle','socket','spar','journal','trenail'])
            tri[roles=='socket'] += [1.15,0,0]
            tri[roles=='trenail'] += [0,1.56,0]
            tri[roles=='spar'] += [0,0,1.1]
            return keep
        return np.ones(len(x),bool)
    compare('hardanger_opera',tri,rgb,views,filters)


if __name__=='__main__':
    main()
