"""python -m scripts.hardanger_naust_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hardanger_naust import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ground='597662',sea='397780',fog='6b9191',kawara='42747a',tar='25414a',red='ac3121',paint='cb4a27',
                  arch='edb665',knee='d87324',foot='984129',head='984129',hull='d79345',
                  slate='2e465d',gold='ffbd39',glass='ffdc87',blue='a83a23',
                  cream='ffeab9',rib='ec9c4b',socket='a13c20',post='aa6233',
                  runner='ab261c',seat='df8848',deck='c48e58')
    name = 'hardanger_naust'
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.67,.46,-1],[0,13,-5],100,None),
             ('interior',[.2,-.10,-1],[0,9,-6],37,None),
             ('section',[0,0,-1],[0,11,0],49,None),
             ('joinery',[.87,.52,-1],[-14.6,4,-.6],6,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            keep = (abs(z)<.51)&(x<-9)&np.isin(r,['foot','head','knee','post','kusabi'])
            keep &= ~((r=='post')&(z<0))
            tri[keep&(r=='kusabi'),:,2] -= 1.5
            return keep
        if i==1:
            return (z>-18.7)&(z<12)&(r!='sea')&(r!='pile')
        if i==2:
            return (z>-.6)&(z<9)
        return np.ones(len(x),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
