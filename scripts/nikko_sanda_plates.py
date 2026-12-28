"""python -m scripts.nikko_sanda_plates [--reload]"""
import sys
import numpy as np
from core.architecture.timber_monuments import builder
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(bed="ad3920",cross="2c958b",pin="ffbc35",halo="ffab17",spire="282739",jewel="ffbd26",terrace="716254",gold='ffc94a', boss='ff6525', leaf='5acdbb', lacquer='282032',
                  hashira='fff4d6', masu='ca3221', makito='32aa9d', hijiki='fff1c7',
                  lattice='c53a25', rail='d43825', baluster='ffe09a', kanawa='252035', ari='282943',
                  court='978577', cheek='72685a', gable='402032', fascia='ecad32',
                  cap='227672', kawara='275453', taruki='c13924', pad='595867')
    path = OUT/'nikko_sanda.glb'
    if '--reload' not in sys.argv:
        export(path,builder('nikko_sanda'))
    tri,rgb,roles = reload(path)
    views = [('exterior',[.19,.43,-1],[0,14,14],106,None),
             ('interior',[.51,.32,-1],[35,12,27],18,(2,22.5)),
             ('section',[-1,0,0],[35,23,24],54,(0,35)),
             ('joinery',[.75,.86,-1],[40,12.45,22],3.9,None)]
    def filters(i):
        x,y,z = tri.mean(1).T
        if i==1:
            return (abs(x-35)<7)&(z<34)&((y<17)|(roles=='shinbashira'))&~np.isin(roles,['kawara','taruki','fascia'])
        if i==2:
            return (x>26)&(z>4)
        if i==3:
            keep = (x>36)&(z<26)&(y<13)&np.isin(roles,['bed','cross','pin'])
            tri[keep&(roles=='cross')] += [0,.61,0]
            tri[keep&(roles=='pin')] += [0,1.63,0]
            return keep
        return np.ones(len(tri),bool)
    compare('nikko_sanda',tri,rgb,views,filters)


if __name__=='__main__':
    main()
