"""python -m scripts.tokoname_ryu_plates [--reload]"""
import sys
import numpy as np
from core.architecture.tokoname_ryu import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(eye='188480',journal='c88142',tenon='b34c20',cotter='ffbc20',
                  spar='994420',earth='796050',pillar='952719',gold='ffc442',
                  light='ffaf29',copper='235c63',louvre='df7937',rib='faca60',
                  arm='bd3321',clay='c76532',brick='8b341b',jar='389794',lip='efac41')
    path = OUT/'tokoname_ryu.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.54,.49,-1],[0,19,0],209,None),
             ('interior',[.45,.37,-1],[0,9,-45],40,None),
             ('section',[0,0,-1],[0,17,-45],40,None),
             ('joinery',[.58,.65,-1],[4.85,26.32,-45],4.6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (z<-36)&(abs(x)<16.99)&(y<21)&~np.isin(roles,['kawara','earth'])
        if i==2:
            return (abs(x)<16.99)&((abs(z+45)<1.5)|((abs(z+45)<9)&np.isin(roles,["earth","brick","ridge","gold","fin"])))
        if i==3:
            keep = (x>0)&(abs(x-5)<2)&(abs(z+45)<2)&np.isin(roles,['eye','journal','tenon','cotter'])
            tri[keep&(roles=='eye'),:,0] -= 1.13
            tri[keep&(roles=='cotter')] += [0,1.4,.222]
            return keep
        return np.ones(len(x),bool)
    compare('tokoname_ryu',tri,rgb,views,filters)


if __name__=='__main__':
    main()
