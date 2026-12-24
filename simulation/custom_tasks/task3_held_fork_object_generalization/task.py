"""Fork-only OOD extension; original T3 containers and scoring are inherited."""
from custom_tasks.task3_held_cutlery_bowl_holder.task import Task3Held


class Task3ForkObjectGeneralization(Task3Held):
    def setup_demo(self, **kwargs):
        assert kwargs['job']['target'] == 'fork' and kwargs['job']['destination'] == 'holder'
        assert kwargs.get('prepared_orientation_command') is not None
        super().setup_demo(**kwargs)

    def placement_pose(self, *args, **kwargs):
        raise RuntimeError('OOD Fork: future expert placement planning is forbidden')

    def play_once(self, *args, **kwargs):
        raise RuntimeError('OOD Fork: expert insertion trajectories are forbidden; initialize or evaluate only')
