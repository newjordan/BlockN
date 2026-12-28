"""python -m scripts.yomeimon_plates [--reload]"""
import sys
import numpy as np
from core.architecture.timber_monuments import builder
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(gold='ffc94a', boss='ff6525', leaf='5acdbb', lacquer='282032',
                  hashira='fff4d6', masu='ca3221', makito='32aa9d', hijiki='fff1c7',
                  lattice='c53a25', rail='d43825', baluster='ffe09a', kanawa='252035', ari='282943',
                  court='978577', cheek='72685a', gable='402032', fascia='ecad32',
                  cap='227672', kawara='275453', taruki='c13924', pad='595867')
    path = OUT/'yomeimon.glb'
    if '--reload' not in sys.argv:
        export(path,builder('yomeimon'))
    tri,rgb,roles = reload(path)
    views = [('exterior',[.39,.51,-1],[0,7,11],79,None),
             ('interior',[-.43,.28,-1],[0,9,-3],23,None),
             ('section',[-1,0,0],[0,11,0],34,(0,0)),
             ('joinery',[.68,.45,-1],[2.5,7.46,-5.9],5.4,None)]

    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (z<10)&(y<17)&(abs(x)<10)&~np.isin(roles,['board','baluster','rail'])
        if i==2:
            return (x<3.2)&(z<14)
        if i==3:
            return (abs(x-2.5)<2.35)&(z<-4)&(y<9.21)&~np.isin(roles,['kanawa','komisen'])
        return np.ones(len(tri),bool)
    compare('yomeimon',tri,rgb,views,filters)


if __name__=='__main__':
    main()
