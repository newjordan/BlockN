"""python -m scripts.himeji_plates [--reload]"""
import sys
import numpy as np
from core.architecture.timber_monuments import builder
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(water='418999', earth='998a70', grass='879469', court='c9bc9c',
                  flight='c4ad96', cheek='827972', eye='201724', oni='375267',
                  stud='ffcb51', gilt='ffbd36', barge='88372b', pendant='42252a')
    path = OUT/'himeji.glb'
    if '--reload' not in sys.argv:
        export(path,builder('himeji_precinct'))
    tri,rgb,roles = reload(path)
    views = [('exterior',[-.36,.92,-1],[15,-6,12],233,None),
             ('interior',[-.55,.5,-1],[46,1,-48],24,(2,-51)),
             ('section',[0,0,-1],[18,10,0],78,(2,0)),
             ('joinery',[.42,.28,-1],[0,20,-8],7.9,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z<-40)&(y<3.7)&~np.isin(roles,['plaster','renji','water'])
        if i==2:
            return z<17
        if i==3:
            return np.isin(roles,['cap','barge','gable','oni','pendant','gilt','stud'])&(z<-5)&(y<22)&(y>18)&(abs(x)<5)
        return np.ones(len(tri),bool)
    compare('himeji',tri,rgb,views,filters)


if __name__=='__main__':
    main()
