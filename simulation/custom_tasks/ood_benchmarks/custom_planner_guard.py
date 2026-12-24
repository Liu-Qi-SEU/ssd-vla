from functools import wraps
def install_planner_initialization_guard(robot_class):
    if robot_class.__dict__.get('_planner_initialization_guard', False):
        return
    original_set_planner=robot_class.set_planner

    @wraps(original_set_planner)
    def set_planner(self,*args,**kwargs):
        try:
            return original_set_planner(self,*args,**kwargs)
        except Exception as error:
            raise SystemExit('Fatal planner initialization failure; refusing to retry an incomplete robot: ' + repr(error)) from error

    robot_class.set_planner=set_planner
    robot_class._planner_initialization_guard=True
