"""python -m scripts.ogido_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ogido import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(paper='fff2ad',mat='cfba76',straw='e8d493',gilt='ffc23b',rail='d34124',
                  shoulder='a85f34',prong='e39951',receiver='b94724',spreader='ffca27',
                  hashira='b03d23',hijiki='bb4621',masu='fcb345',fanrib='a6552b',
                  step='c5bca9',core='867768',purlin='ba3920',ridge='d99536')
    path = OUT/'ogido.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.36,.55,1],[0,8,-12],124,None),
             ('interior',[.49,.39,1],[0,9,-29],43,None),
             ('section',[-1,0,0],[0,10,-14],78,(0,0)),
             ('joinery',[.59,.55,-1],[3,16,-41],5.1,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (roles!="ishi")&(z<-17)&(y<17.1)&(abs(x)<21)
        if i==3:
            keep = (abs(x-3)<.6)&(z<-25)&np.isin(roles,['receiver','shoulder','prong','spreader'])
            tri[roles=="receiver",:,0] += 1.75
            tri[roles=='spreader',:,2] -= .92
            for sign in (-1,1):
                tri[(roles=='prong')&((x-3)*sign>0),:,0] += sign*.32
            return keep
        return np.ones(len(tri),bool)
    compare('ogido',tri,rgb,views,filters)


if __name__=='__main__':
    main()
