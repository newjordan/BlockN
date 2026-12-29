"""python -m scripts.gwynedd_telyn_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gwynedd_telyn import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ground='597662',string='ffd657',peg='ffab31',blade='cb723b',gable='952f28',sea='397780',fog='6b9191',kawara='42747a',tar='25414a',red='ac3121',paint='cb4a27',
                  arch='edb665',knee='d87324',foot='984129',head='984129',hull='d79345',
                  slate='2e465d',gold='ffbd39',glass='ffdc87',blue='a83a23',
                  cream='ffeab9',rib='ec9c4b',socket='a13c20',post='aa6233',
                  runner='ab261c',seat='df8848',deck='c48e58')
    name = 'gwynedd_telyn'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[1,.42,-.71],[0,15,0],104,None),
             ('interior',[.43,.14,1],[0,16,-14],44,None),
             ('section',[0,0,-1],[0,14,0],46,None),
             ('joinery',[-.64,.46,-1],[0,23,-.4],5,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(z)<.8)&np.isin(r,['blade','peg'])
            tri[keep&(r=='peg'),:,2] -= 1.65
            return keep
        if i==1:
            return (z<1)&(z>-36.8)&(r!='ground')
        if i==2:
            return (z>-.6)&(z<3)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
