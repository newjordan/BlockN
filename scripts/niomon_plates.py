"""python -m scripts.niomon_plates [--reload]"""
import sys
import numpy as np
from core.architecture import niomon
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(hashira='c54020', hijiki='d5512e', masu='ffc360', makito='4e8074',
                  rail='d6441d', pedestal='503930', panel='ebb350', gold='ffcd59',
                  lacquer='a33921', hair='221c19', runner='a44225', shaft='d89654',
                  ear='99472a', shoe='ffbd46', lattice='55291b', paper='fff3d6')
    path = OUT/'niomon.glb'
    if '--reload' not in sys.argv:
        export(path,niomon.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.57,.55,-1],[0,14,16],96,None),
             ('interior',[.32,.19,-1],[10,9.6,-2],9,(2,-4.2)),
             ('section',[1,0,0],[0,17,16],82,(0,0)),
             ('joinery',[1,.64,-.82],[23.3,9.95,1.75],2.4,None)]

    def filters(i):
        if i==3:
            keep = np.isin(roles,['runner','ear','shaft','shoe']) & (tri[:,:,0].min(1)>22)
            tri[roles=='runner',:,1] += .44
            tri[roles=='shoe',:,2] -= .56
            return keep
        return np.ones(len(tri),bool)
    compare('niomon',tri,rgb,views,filters)


if __name__=='__main__':
    main()
