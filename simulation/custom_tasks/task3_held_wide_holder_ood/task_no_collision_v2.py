"""Online outcome for the isolated wide-Holder collision-free protocol."""

from custom_tasks.task3_held_wide_holder_ood.task import Task3HeldWideHolder
from custom_tasks.task3_held_wide_holder_ood.success_no_collision_v2 import score


class Task3HeldWideHolderNoCollision(Task3HeldWideHolder):
    def outcome(self):
        return score(super().outcome())
