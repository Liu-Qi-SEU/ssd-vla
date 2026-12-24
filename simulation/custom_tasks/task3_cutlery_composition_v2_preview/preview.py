import numpy as np


def material(scene, srgb):
    import sapien.core as sapien
    c = np.asarray(srgb, dtype=float) / 255
    linear = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    return sapien.render.RenderMaterial(base_color=[*linear, 1.], metallic=0., roughness=.95)
