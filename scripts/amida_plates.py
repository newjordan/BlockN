"""python -m scripts.amida_plates [--reload]"""
import sys
import numpy as np
from core.architecture.amida import members
from .tenshukaku_plates import COLORS, OUT, compare, export, reload


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    COLORS.update(terrace="ac9980",plinth="867765",cheek="b52e16",panel="952922",hashira="cd4522",
                  spoke="dc6321",haunch="2b8986",saddle="ffb533",petal="ffc445",silk="f19422",drop="e74212",
                  boss="d08a16",gold="ffb736",robe="48867c",hair="253b42",bronze="e19c43",lotus="e26154")
    path = OUT/'amida.glb'
    if '--reload' not in sys.argv:
        export(path,members)
    tri,rgb,roles = reload(path)
    views = [("exterior",[.45,.42,-1],[0,8,0],166,None),
             ("interior",[.25,.13,-1],[0,10,0],23,(2,-9)),
             ("section",[0,0,-1],[0,13,0],62,(2,0)),
             ("joinery",[.6,.8,-1],[7.5,14.9,0],3.8,None)]

    def filters(i):
        if i==3:
            x,y,z = tri.mean(1).T
            keep = np.isin(roles,["spoke","haunch","saddle"]) & (abs(z)<x*.132)
            tri[roles=="spoke",:,1] += .82
            return keep
        return np.ones(len(tri),bool)
    compare("amida",tri,rgb,views,filters)


if __name__=='__main__':
    main()
