"""Fixed proximal skin alignment for the bilateral MS-Human derivative.

Build a separate model in memory. Move entire capsules laterally in the
finger frames, identically on the two reflected sides. Retain dimensions,
end pads, bone geometry, inertials and collision parameters. Reinstate the
three adjacent proximal pairs per hand that the source XML excludes.
"""

import xml.etree.ElementTree as ET
from contextlib import contextmanager
from unittest.mock import patch

import lift_scene
import mujoco as mj
import numpy as np
from bilateral import build_xml

SHIFT_MM = {2: 1.45, 3: 1.25, 4: -1.05, 5: -2.75}


def aligned_xml(path):
    root = ET.fromstring(build_xml(path))
    contact = root.find("contact")
    for prefix in ("", "L_"):
        for i in range(2, 5):
            first = f"{prefix}{i}proxph"
            second = f"{prefix}{i + 1}proxph"
            item = contact.find(f"exclude[@body1='{first}'][@body2='{second}']")
            if item is None:
                raise ValueError(f"Unexpected exclusion list: {first}/{second}")
            contact.remove(item)
    return ET.tostring(root, encoding="unicode")


@contextmanager
def aligned():
    """Scope the model factory change to a single-process scene build."""
    with patch.object(lift_scene, "build_xml", aligned_xml):
        yield


def check_model(before, after):
    if after.nexclude != before.nexclude - 6:
        raise ValueError("Missing finger collision pairs")
    for key in (
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "body_pos",
        "geom_quat",
        "geom_size",
        "geom_friction",
        "geom_contype",
        "geom_conaffinity",
        "jnt_range",
        "dof_damping",
    ):
        if not np.array_equal(getattr(before, key), getattr(after, key)):
            raise ValueError("Unexpected model change: " + key)
    shift = np.zeros_like(before.geom_pos)
    for prefix in ("", "L_"):
        for i, x in SHIFT_MM.items():
            geom = before.geom(f"{prefix}{i}proxph_skin_r").id
            shift[geom, 0] = x * 1.0e-3
    np.testing.assert_allclose(
        after.geom_pos - before.geom_pos, shift, atol=1.0e-12, rtol=0.0
    )


def place_skin(cfg):
    """Keep original computed inertias. Change collision and visual centers.

    Pad only broad-phase search boxes by the distance of the translation.
    This conservative bound covers every displaced capsule including the
    corresponding leaf. No narrow-phase size or contact margin changes.
    """
    model, data = cfg[:2]
    for prefix in ("", "L_"):
        for i, x in SHIFT_MM.items():
            g = model.geom(f"{prefix}{i}proxph_skin_r").id
            b = model.geom_bodyid[g]
            start = model.body_bvhadr[b]
            count = model.body_bvhnum[b]
            if start < 0 or count <= 0:
                raise ValueError("No body bounding tree")
            model.geom_pos[g, 0] += x * 0.001
            model.bvh_aabb[start : start + count, 3:] += abs(x) * 0.001
    mj.mj_forward(model, data)
    return cfg


def aligned_scene(hz, plan):
    from alternate import scene

    with aligned():
        return place_skin(scene(hz, plan))
