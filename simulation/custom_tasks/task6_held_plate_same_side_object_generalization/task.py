"""Only the supports' left/right assignment differs from the legacy VI scene."""
from custom_tasks.task6_held_plate_object_generalization.task import task6_held_plate_object_generalization
from .protocol import shelf_on_left


class Task6PlateSameSide(task6_held_plate_object_generalization):
    def load_actors(self):
        # The legacy seed/layout still selects the arm and all random draws.
        # Assign supports before building physics; never move the held object.
        self.shelf_on_left = shelf_on_left(self.execution_arm, self.destination)
        super().load_actors()
