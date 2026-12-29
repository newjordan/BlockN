"""python -m scripts.ushguli_koshki_plates [--reload]"""
import sys
import numpy as np
from core.architecture.ushguli_koshki import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(rock="80868c",honey="cd8f53",bark="936243",ash="70828b",slate="475261",pin="ffbb19",arm="d97128",bearer="923421",red="ab241c",sun="ffc13e",rug="12626c")
    name = "ushguli_koshki"
    path = OUT/f'{name}.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,r = reload(path)
    views = [('exterior',[.59,.52,-1],[0,23,20],101,None),
             ('interior',[.24,.95,-1],[0,33,0],14,(2,-3.6)),
             ('section',[1,0,0],[0,21,0],48,(0,0)),
             ('joinery',[1,.59,-.45],[0,32,-3.6],9,None)]
    x,y,z = tri.mean(1).T.copy()
    def filters(i):
        if i==3:
            tri[r=='arm',:,1] += 1
            tri[r=='pin',:,1] += 2.5
            return (abs(x)<5.1)&(abs(y-30.6)<1)&(z<1)&np.isin(r,['bearer','arm','pin'])&((r=='bearer')|(abs(x)<.4))
        if i==1:
            return (abs(x)<6)&(y<35.8)&(y>30)&(z<6)&~((r=="post")&(z<0))
        if i==2:
            return (abs(x)<8.2)&(z<9)
        return np.ones(len(r),bool)
    compare(name,tri,rgb,views,filters)


if __name__=='__main__':
    main()
