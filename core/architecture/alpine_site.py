"""Neuschwanstein DGM1 crop. Heights in metres above the lower ward (961.75 m NHN).
Bavarian Surveying Administration, CC BY 4.0. See docs/NEUSCHWANSTEIN.md.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np


@lru_cache(maxsize=1)
def _raster():
    return np.load(Path(__file__).with_name('data')/'neuschwanstein_dem.npz')['elevation']


def bedrock(x,n):
    # The surveyed peak centres register to the OSM plan via this planar offset.
    u=np.clip(np.asarray(x)+156.36,0,299.99);v=np.clip(np.asarray(n)+146.97,0,299.99)
    a,b=u.astype(int),v.astype(int);du,dv=u-a,v-b;h=_raster()
    return ((1-du)*(1-dv)*h[b,a]+du*(1-dv)*h[b,a+1]+(1-du)*dv*h[b+1,a]+du*dv*h[b+1,a+1])-961.75
