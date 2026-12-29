"""python -m scripts.gondar_selam_plates [--reload]"""
import sys
import numpy as np
from core.architecture import gondar_selam
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    COLORS.update(ring='df702d',ray='ffb347',pin='14caba',reed='bc8038',honey='da9d41',
                  straw='efbb65',copper='934422',green='127762',gold='ffcd36',red='ce3525',
                  blue='21498b',ivory='fff3be',post='ae582a',bench='985d37',lining='b76b32')
    path = OUT/'gondar_selam.glb'
    if '--reload' not in sys.argv:
        export(path,gondar_selam.members)
    tri,rgb,roles = reload(path)
    views = [('exterior',[.45,.46,-1],[0,15,0],76,None),
             ('interior',[.38,.22,-1],[0,8,6],30,(2,0)),
             ('section',[0,0,-1],[0,18,0],61,(2,0)),
             ('joinery',[.8,.55,1],[0,19.6,6.7],4.9,None)]

    def filters(i):
        if i==3:
            keep = np.isin(roles,['ring','ray','pin'])&(np.abs(tri[:,:,0]).max(1)<1.1)
            tri[roles=='ray',:,2] += 1.46
            pins = roles=='pin'
            tri[pins,:,0] += np.where(tri[pins,:,1]>19.7,1.55,-1.55)
            return keep
        return np.ones(len(tri),bool)
    compare('gondar_selam',tri,rgb,views,filters)


if __name__=='__main__':
    main()
