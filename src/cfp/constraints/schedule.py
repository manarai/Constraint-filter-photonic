"""
schedule.py
-----------
ConstraintSchedule: maps time t → constraint parameter dict.
Built from a list of Stage objects.
"""

from .stages import Stage


class ConstraintSchedule:
    """
    A time-ordered sequence of developmental stages.

    Parameters
    ----------
    stages : list of Stage
    """

    def __init__(self, stages: list):
        self.stages = sorted(stages, key=lambda s: s.t_start)

    def get(self, t: float) -> dict:
        """
        Return constraint parameters at time t.
        Falls back to the last stage if t exceeds all stage windows.
        """
        for stage in self.stages:
            if stage.contains(t):
                return stage.to_dict()
        # After all stages: use last stage values
        return self.stages[-1].to_dict()

    def stage_names(self):
        return [s.name for s in self.stages]

    @classmethod
    def from_config(cls, schedule_config: dict) -> "ConstraintSchedule":
        """Build from a loaded YAML schedule config dict."""
        stages = [Stage.from_dict(d) for d in schedule_config["stages"]]
        return cls(stages)

    @classmethod
    def static(cls, curvature_bias=0.8, arrest=1.0, t_end=5000) -> "ConstraintSchedule":
        """Convenience: single static stage."""
        s = Stage(
            name="static",
            t_start=0,
            t_end=t_end,
            curvature_bias=curvature_bias,
            arrest=arrest,
        )
        return cls([s])

    def trace(self, t_values):
        """Return list of constraint dicts for each t in t_values."""
        return [self.get(t) for t in t_values]
