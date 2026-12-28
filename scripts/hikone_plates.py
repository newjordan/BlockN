"""python -m scripts.hikone_plates [--reload]"""
import sys
import numpy as np
from core.architecture.hikone import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(crag='70685b',stream='437c89',drawKey='ffb526',fork='a24122',
                  drawGirder='d58b4a',bed='633322',span='d59452',guard='ae3724',abutment='887865')
    path = OUT/'hikone.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.46,.55,-1],[21,7,10],111,None),
             ('interior',[-.55,.84,-1],[41,8,0],25,None),
             ('section',[0,0,-1],[22,7,0],86,(2,0)),
             ('joinery',[-.54,.67,-1],[18.8,6.45,-1.65],4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (tri[:,:,0].max(1)>28)&(z<7)&(y>5.4)&(y<10.5)&(z>-5)
        if i==2:
            return (z<9)&(roles!='crag')&(roles!='stream')
        if i==3:
            tri[roles=='drawGirder',:,1] += .85
            tri[roles=='drawKey',:,2] -= .97
            return np.isin(roles,['drawGirder','fork','drawKey','bed'])&((z<0)|(roles=='bed'))&(x<30)
        return np.ones(len(tri),bool)
    compare('hikone',tri,rgb,views,filters)


if __name__=='__main__':
    main()
