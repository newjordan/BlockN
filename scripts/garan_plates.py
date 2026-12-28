"""python -m scripts.garan_plates"""
import numpy as np
from core.architecture.garan import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(gravel='caba9e',paving='978974',plinth='968878',pad='847c72',
                  hashira='bf3f21',column='b6361d',post='ba4521',rail='c93519',
                  gilt='f5bb48',water='408390',eave_roof='40526a',bellroof='475975',
                  panel='efe0bb',paper='fff3cc',sorin='c18f38',bonsho='457767',
                  king='d59245',plate='cd6038',ridgebeam='bb4427',masu='e29645')
    path = OUT/'garan.glb'
    export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.35,1,-1],[0,6,-16],143,None),
             ('interior',[-.43,.44,-1],[40,2,31],16,(2,24)),
             ('section',[-1,0,0],[0,9,-18],132,(0,-.1)),
             ('joinery',[.52,.34,-1],[38.4,3.3,30],2.2,None)]
    centers = tri.mean(1)

    def filters(i):
        if i in (1,3):
            return ((centers[:,0]>34) & (centers[:,2]>(28 if i==3 else 23)) &
                    (centers[:,2]<(32 if i==3 else 43)) &
                    ~np.isin(roles,['kawara','ridge','gravel','taruki'] if i==3 else ['kawara','ridge','gravel']))
        return np.ones(len(tri),bool)
    compare('garan',tri,rgb,views,filters)


if __name__ == '__main__':
    main()
