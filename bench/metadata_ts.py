from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class TargetSpec:
    name: str # column name
    type: str # "num" | "cat"
    channel: int # index in BenchTS.series
    role: str = "target" # "target" (scored) | "extra" (not scored)
    evaluate: bool = True # included in the table averages (targets only)
    classes: Optional[list] = None # code -> label (index = integer code)


@dataclass
class MetadataTS:
    targets: list # list[TargetSpec], in series-component order

    # funcs to count down target & {type}
    def numeric(self):
        return [t for t in self.targets if t.type == "num" and t.role == "target"]
    def categorical(self):
        return [t for t in self.targets if t.type == "cat" and t.role == "target"]

    @property
    def n_num(self):
        return len(self.numeric())
    @property
    def n_cat(self):
        return len(self.categorical())


@dataclass
class BenchTS:
    series: Any # darts TimeSeries (numeric + integer encoded cats)
    ts_metadata: MetadataTS
    time_index: Optional[Any] = None # timestamps (kept for later stuff -> plots, future covariates)
