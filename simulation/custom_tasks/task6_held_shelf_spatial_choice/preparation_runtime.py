"""Defer unused planners during replay-only preparation; physics is unchanged.

Initialization replays recorded joint paths. Endpoint IK initializes the original
selected-arm planner on demand. Formal model evaluation never installs this.
"""


def install_replay_planners():
    import envs.robot.robot as module
    original = module.CuroboPlanner
    if getattr(original, '_spatial_replay_lazy', False):
        return

    class ReplayPlanner(original):
        _spatial_replay_lazy = True

        def __init__(self, *args, **kwargs):
            self._spatial_args = args
            self._spatial_kwargs = kwargs
            self._spatial_ready = False

        def __getattr__(self, name):
            if not self.__dict__.get('_spatial_ready', False):
                self._spatial_ready = True
                original.__init__(self, *self._spatial_args, **self._spatial_kwargs)
            if name in self.__dict__:
                return self.__dict__[name]
            raise AttributeError(name)

    module.CuroboPlanner = ReplayPlanner
