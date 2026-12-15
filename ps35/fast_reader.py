"""TipVoxel with the two signal volumes held in memory.

TipVoxel's own reader fetches a few compressed values from disk on every lookup, and its
dynamics model looks up the map dozens of times per call. Here both volumes are read once
(about 1 GB of RAM, shared by every simulator opened on the same file) and TipVoxel's own
reader, dynamics and Simulator code then run unchanged on the in-memory arrays, so readings
are identical; only the source of the numbers differs.

    from fast_reader import FastSimulator
    with FastSimulator() as sim:          # same API as TipVoxel_API.Simulator
        sim.reset(10.0, 10.0, 30.0)
        reading = sim.measure(10.0, 10.0, 0.0, dwell_s=0.001)

`python -I ps35/check_fast_reader.py` verifies the equivalence and reports the speed-up.
"""
import os
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
TIPVOXEL_DIR = PROJECT_DIR / "vendor" / "TipVoxel"
DATA_PATH = PROJECT_DIR / "data" / "zenodo_25105350" / "CoPc_Current_FrequencyShift_clean.h5"

if str(TIPVOXEL_DIR) not in sys.path:
    sys.path.insert(0, str(TIPVOXEL_DIR))

import TipVoxel_API  # noqa: E402
from TipVoxel_1_1 import CHANNELS, CleanDataReader  # noqa: E402


_VOLUME_CACHE = {}  # (path, modification time) -> {channel: read-only array}


class _MemoryFile:
    """Stands in for the open HDF5 file: the signal volumes come from memory, the rest from the file."""

    def __init__(self, h5, volumes):
        self._h5, self._volumes = h5, volumes

    def __getitem__(self, name):
        volume = self._volumes.get(name)
        return self._h5[name] if volume is None else volume

    def __contains__(self, name):
        return name in self._h5

    @property
    def attrs(self):
        return self._h5.attrs

    def close(self):
        self._h5.close()


class MemoryReader(CleanDataReader):
    """TipVoxel's CleanDataReader, reading the two signal volumes from memory.

    Only where the numbers are stored changes. Validation, bracketing and trilinear
    interpolation are the parent's own code.
    """

    def __enter__(self):
        super().__enter__()
        try:
            key = (str(self.path), os.path.getmtime(self.path))
            volumes = _VOLUME_CACHE.get(key)
            if volumes is None:
                volumes = {name: self.h5[name][...] for name in CHANNELS}
                for volume in volumes.values():
                    volume.setflags(write=False)  # shared between simulators, so read-only
                _VOLUME_CACHE.clear()             # keep one file in memory at a time
                _VOLUME_CACHE[key] = volumes
        except BaseException:
            self.__exit__()
            raise
        self.h5 = _MemoryFile(self.h5, volumes)
        return self


class FastSimulator(TipVoxel_API.Simulator):
    """TipVoxel's Simulator, constructed on a MemoryReader. Same methods, same readings."""

    def __init__(self, data_path=None, **settings):
        original = TipVoxel_API.CleanDataReader
        TipVoxel_API.CleanDataReader = MemoryReader  # the only place Simulator names its reader is __init__
        try:
            super().__init__(DATA_PATH if data_path is None else data_path, **settings)
        finally:
            TipVoxel_API.CleanDataReader = original
