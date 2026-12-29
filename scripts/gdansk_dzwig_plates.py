"""python -m scripts.gdansk_dzwig_plates [--reload]"""
import sys
import numpy as np
from core.architecture.gdansk_dzwig import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(king='bc582c',key='ffbe22',pivot='efad32',jib='198c87',sill='945130',
                  ballast='384655',tile='a73c21',glass='598595',gable='e1ac69',vane='ffba23',
                  cargo='c78338',mast='593224',belt='ad5227',rafter='a46541')
    path = OUT/'gdansk_dzwig.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.53,.42,1],[0,29,6],136,None),
             ('interior',[.6,.55,1],[0,19,11],33,None),
             ('section',[1,.03,.08],[0,32,11],71,None),
             ('joinery',[1,.42,.64],[0,18.6,12],8,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==1:
            return (abs(x)<11)&(y<23.22)&(y>15.6)&~np.isin(roles,['glass','cross','plaster','knee'])
        if i==2:
            return (x>-11)&(x<.9)
        if i==3:
            keep = (abs(x)<2.8)&(y>=16)&(y<23)&np.isin(roles,['king','key','pivot','jib','sill','ballast'])
            for r,d in [('pivot',[2.55,0,0]),('key',[-2,0,0]),('jib',[0,1.35,0]),('ballast',[0,1.35,0])]:
                tri[keep&(roles==r)] += d
            return keep
        return np.ones(len(x),bool)
    compare('gdansk_dzwig',tri,rgb,views,filters)


if __name__=='__main__':
    main()
