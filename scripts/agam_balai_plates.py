"""python -m scripts.agam_balai_plates [--reload]"""
import sys
import numpy as np
from core.architecture.agam_balai import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(head='158d88',leg='ce6328',peg='ffce54',horn='ffb22a',crest='ca4520',
                  ijuk='293442',fibre='364455',slate='242a33',gilt='ffbe41',leaf='18938a',
                  lacquer='a42c19',pillar='ac431f',mat='ffdc8a',binding='f3bb42',tie='bb5122')
    path = OUT/'agam_balai.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.67,-1],[0,14,0],138,None),
             ('interior',[.55,.58,-1],[38,9,0],36,(2,-4)),
             ('section',[0,0,-1],[38,18,0],43,(2,0)),
             ('joinery',[1,.65,-.61],[40,16.55,0],5,None)]
    x,y,z = tri.mean(1).T
    def filters(i):
        hall = (abs(x-38)<18)&(abs(z)<14)
        if i==1:
            return hall&~np.isin(roles,['ijuk','fibre','slate','rib','binding','crest','spine','horn','king'])
        if i==2:
            return hall
        if i==3:
            keep = hall&(abs(x-40)<1)&np.isin(roles,['head','leg','peg'])
            tri[keep&(roles=='head')] += [0,.85,0]
            tri[keep&(roles=='peg')] += [1.45,.85,0]
            return keep
        return np.ones(len(tri),bool)
    compare('agam_balai',tri,rgb,views,filters)


if __name__=='__main__':
    main()
