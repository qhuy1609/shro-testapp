import math

import numpy as np

from shro_testapp.geometry import aspect_ratio, bbox_from_mask, torso_angle_from_vertical_deg
from shro_testapp.models import Landmark


def test_torso_angle_vertical_and_horizontal():
    hip = Landmark(0.5, 0.7)
    upright = Landmark(0.5, 0.3)
    horizontal = Landmark(0.9, 0.7)
    assert math.isclose(torso_angle_from_vertical_deg(upright, hip), 0.0, abs_tol=1e-6)
    assert math.isclose(torso_angle_from_vertical_deg(horizontal, hip), 90.0, abs_tol=1e-6)


def test_bbox_from_mask_and_aspect_ratio():
    mask = np.zeros((100, 200), dtype=np.float32)
    mask[20:70, 40:140] = 1.0
    box = bbox_from_mask(mask)
    assert box == (40, 20, 140, 70)
    assert math.isclose(aspect_ratio(box), 2.0)
