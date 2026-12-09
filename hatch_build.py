import re

from hatchling.metadata.plugin.interface import MetadataHookInterface


class PythonClassifiersHook(MetadataHookInterface):
    def update(self, metadata):
        requirement = metadata["requires-python"]
        bounds = re.fullmatch(r">=3\.(\d+),\s*<3\.(\d+)", requirement)
        if not bounds:
            raise ValueError(f"Expected a bounded Python 3 version range, got {requirement!r}")
        first, stop = map(int, bounds.groups())
        if first >= stop:
            raise ValueError(f"Empty Python support range: {requirement!r}")
        prefix = "Programming Language :: Python :: 3"
        metadata["classifiers"] = [prefix, *(f"{prefix}.{n}" for n in range(first, stop))]
