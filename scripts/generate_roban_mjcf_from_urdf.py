#!/usr/bin/env python3
"""Generate the Roban MuJoCo model from the URDF used by IsaacLab training."""

from __future__ import annotations

import argparse
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from bfm.manager_envs.config.roban.roban_spec import load_bfmzero_roban_spec


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URDF = REPO_ROOT / "bfm/data/robots/roban_s22/urdf/biped_s17.urdf"
DEFAULT_OUTPUT = REPO_ROOT / "bfm/data/robots/roban_s22/xml/biped_s17_from_urdf.xml"


def _make_floating_urdf(source: Path, destination: Path) -> None:
    tree = ET.parse(source)
    root = tree.getroot()
    compiler = root.find("mujoco/compiler")
    if compiler is None:
        mujoco_extension = root.find("mujoco")
        if mujoco_extension is None:
            mujoco_extension = ET.SubElement(root, "mujoco")
        compiler = ET.SubElement(mujoco_extension, "compiler")
    compiler.set("meshdir", str((source.parent / "../meshes").resolve()))
    compiler.set("fusestatic", "false")
    compiler.set("discardvisual", "false")
    compiler.set("balanceinertia", "true")

    if root.find("./link[@name='world']") is not None:
        raise ValueError(f"{source} already defines a link named 'world'.")
    root.insert(1, ET.Element("link", {"name": "world"}))
    floating_joint = ET.Element("joint", {"name": "dummy_to_base_link", "type": "floating"})
    ET.SubElement(floating_joint, "parent", {"link": "world"})
    ET.SubElement(floating_joint, "child", {"link": "base_link"})
    root.append(floating_joint)
    tree.write(destination, encoding="utf-8", xml_declaration=True)


def _add_actuators(root: ET.Element) -> None:
    existing = root.find("actuator")
    if existing is not None:
        root.remove(existing)
    actuator = ET.SubElement(root, "actuator")
    spec = load_bfmzero_roban_spec("roban/roban_21dof")
    for joint_name, effort_limit in zip(spec.dof_names, spec.effort_limits):
        ET.SubElement(
            actuator,
            "motor",
            {
                "name": f"{joint_name}_motor",
                "joint": joint_name,
                "gear": "1",
                "ctrllimited": "true",
                "ctrlrange": f"{-float(effort_limit):g} {float(effort_limit):g}",
            },
        )


def _name_tuple(model: mujoco.MjModel, obj_type: mujoco.mjtObj, count: int) -> tuple[str | None, ...]:
    return tuple(mujoco.mj_id2name(model, obj_type, index) for index in range(count))


def _assert_close(label: str, actual: np.ndarray, expected: np.ndarray, atol: float = 2.0e-5) -> None:
    if actual.shape != expected.shape:
        raise AssertionError(f"{label} shape mismatch: {actual.shape} != {expected.shape}")
    max_error = float(np.max(np.abs(actual - expected))) if actual.size else 0.0
    if max_error > atol:
        raise AssertionError(f"{label} max error {max_error:.9g} > {atol:.9g}")


def _validate_generated(reference: mujoco.MjModel, generated: mujoco.MjModel) -> None:
    for obj_type, count_name in (
        (mujoco.mjtObj.mjOBJ_BODY, "nbody"),
        (mujoco.mjtObj.mjOBJ_JOINT, "njnt"),
        (mujoco.mjtObj.mjOBJ_GEOM, "ngeom"),
    ):
        reference_names = _name_tuple(reference, obj_type, getattr(reference, count_name))
        generated_names = _name_tuple(generated, obj_type, getattr(generated, count_name))
        if reference_names != generated_names:
            raise AssertionError(f"{obj_type.name} names differ after generation")

    for field in (
        "body_mass",
        "body_ipos",
        "body_iquat",
        "body_inertia",
        "body_pos",
        "body_quat",
        "jnt_pos",
        "jnt_axis",
        "jnt_type",
        "geom_pos",
        "geom_quat",
        "geom_size",
        "geom_type",
    ):
        _assert_close(field, np.asarray(getattr(generated, field)), np.asarray(getattr(reference, field)))

    spec = load_bfmzero_roban_spec("roban/roban_21dof")
    actuator_joints = []
    for actuator_id in range(generated.nu):
        joint_id = int(generated.actuator_trnid[actuator_id, 0])
        actuator_joints.append(mujoco.mj_id2name(generated, mujoco.mjtObj.mjOBJ_JOINT, joint_id))
    if tuple(actuator_joints) != spec.dof_names:
        raise AssertionError(f"Actuator order mismatch: {tuple(actuator_joints)} != {spec.dof_names}")


def generate(source: Path, output: Path) -> None:
    source = source.expanduser().resolve()
    output = output.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="roban_mjcf_", dir=source.parent) as temp_dir_raw:
        temp_dir = Path(temp_dir_raw)
        floating_urdf = temp_dir / source.name
        raw_mjcf = temp_dir / output.name
        _make_floating_urdf(source, floating_urdf)
        reference = mujoco.MjModel.from_xml_path(str(floating_urdf))
        mujoco.mj_saveLastXML(str(raw_mjcf), reference)

        tree = ET.parse(raw_mjcf)
        root = tree.getroot()
        root.set("model", "roban_s17_from_training_urdf")
        compiler = root.find("compiler")
        if compiler is None:
            compiler = ET.Element("compiler")
            root.insert(0, compiler)
        compiler.set("angle", "radian")
        compiler.set("meshdir", "../meshes/")
        root.insert(0, ET.Comment(f" Generated from {source.relative_to(REPO_ROOT)}; do not edit by hand. "))
        _add_actuators(root)
        ET.indent(tree, space="  ")
        tree.write(output, encoding="utf-8", xml_declaration=False)

    generated = mujoco.MjModel.from_xml_path(str(output))
    _validate_generated(reference, generated)
    print(
        f"Generated {output}\n"
        f"  source={source}\n"
        f"  nq={generated.nq} nv={generated.nv} nu={generated.nu} "
        f"nbody={generated.nbody} njnt={generated.njnt} ngeom={generated.ngeom}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    generate(args.source, args.output)


if __name__ == "__main__":
    main()
