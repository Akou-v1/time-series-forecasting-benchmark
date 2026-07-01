from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class TargetSpec:
    name: str # column name
    type: str # "num" | "cat"
    channel: int # index in BenchTS.series
    role: str = "target" # "target" only for now 
    classes: Optional[list] = None # code -> label (index = integer code)


@dataclass
class MetadataTS:
    targets: list # list[TargetSpec], in series-component order

    def numeric(self):
        return [t for t in self.targets if t.type == "num"]
    def categorical(self):
        return [t for t in self.targets if t.type == "cat"]

    @property
    def n_num(self):
        return len(self.numeric())
    @property
    def n_cat(self):
        return len(self.categorical())


@dataclass
class BenchTS:
    name: str
    series: Any # darts TimeSeries (numeric + integer-coded cats)
    ts_metadata: MetadataTS
    time_index: Optional[Any] = None # timestamps
