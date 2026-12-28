"""python -m scripts.ikane_plates [--reload]"""
import sys
import numpy as np
from core.architecture import ikane
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(terrace='756963',apronstone='53665c',bronze='28796f',rib='eeb551',
                  stud='f9cb65',boss='db9944',capstone='37605c',pendant='ba5025',
                  packer='f6c249',tusk='59c7bc',yoke='c38a50',lag='deb278',roller='924228',
                  pillar='c14324',pier='9d3620',plate='dd6931',renji='be4227')
    path = OUT/'ikane.glb'
    if '--reload' not in sys.argv:
        export(path,ikane.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.52,.52,-1],[0,3,-21],130,None),
             ('interior',[.52,.42,-1],[0,15,0],34,None),
             ('section',[0,0,-1],[0,19,0],48,(2,0)),
             ('joinery',[.65,.51,-1],[2,26,-2],5,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x)<16)&(y<28)&(z>-9)
        if i==2:
            return abs(x)<23
        if i==3:
            keep = (x>0)&(z<0)&np.isin(roles,['yoke','pendant','packer','tusk'])
            tri[roles=='tusk',:,2] -= 1.2
            tri[roles=='yoke',:,1] -= .45
            return keep
        return np.ones(len(tri),bool)
    compare('ikane',tri,rgb,views,filters)


if __name__=='__main__':
    main()
