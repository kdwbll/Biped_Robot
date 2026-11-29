"""Build the MuJoCo R10 variant from the SolidWorks sole and baseline feet."""
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parent
BASELINE_NAME = "diagnostic_post_shaft_fix_gear_phase_25.xml"
R10_NAME = "diagnostic_post_shaft_fix_gear_phase_25_r10.xml"
MESH_DIR = Path("meshes_foot_r10")


def build():
    baseline = (ROOT / BASELINE_NAME).read_text(encoding="utf-8")
    model = ET.fromstring(baseline)
    sole = trimesh.load_mesh(ROOT / MESH_DIR / "solidworks_sole_mm.stl")
    if not sole.is_volume:
        raise ValueError("Expected a closed, outward-oriented SolidWorks sole")

    # Rotation of the L0 assembly export and the reflected Z convention in L1.
    sine = -0.008218359988279578
    cosine = np.sqrt(1 - sine**2)
    orientations = [
        np.array([[cosine, sine, 0], [-sine, cosine, 0], [0, 0, 1]]),
        np.diag([1, 1, -1]),
    ]
    for leg, orientation in enumerate(orientations):
        name = f"L{leg}_mesh6"
        mesh = model.find(f"./asset/mesh[@name='{name}']")
        originals = list(trimesh.load_mesh(ROOT / mesh.attrib["file"]).split())
        # The bottom solid is the only component matching the CAD sole's
        # 125 × 49 × 25 mm envelope when expressed in the part coordinate frame.
        candidates = [
            part for part in originals
            if np.allclose(np.ptp(part.vertices @ orientation.T, axis=0), sole.extents, atol=0.02)
        ]
        if len(candidates) != 1:
            raise ValueError(f"Expected one replaceable sole for {name}")
        old_sole = candidates[0]
        old_local = old_sole.vertices @ orientation.T
        translation = old_local.min(axis=0) - sole.bounds[0]
        placed = sole.copy()
        placed.vertices = (sole.vertices + translation) @ orientation
        if np.linalg.det(orientation) < 0:
            placed.invert()
        if not np.allclose((placed.vertices @ orientation.T).max(axis=0), old_local.max(axis=0), atol=0.02):
            raise ValueError(f"R10 sole does not align with the R20 envelope for {name}")
        combined = trimesh.util.concatenate([part for part in originals if part is not old_sole] + [placed])
        relative_path = (MESH_DIR / f"L{leg}_foot_mm.stl").as_posix()
        combined.export(ROOT / relative_path)
        baseline, count = re.subn(
            rf'(<mesh name="{name}" file=")[^"]+(")',
            rf'\g<1>{relative_path}\2',
            baseline,
        )
        if count != 1:
            raise ValueError(f"Unable to update the mesh asset {name}")
    (ROOT / R10_NAME).write_text(baseline, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    build()
