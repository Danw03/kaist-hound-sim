"""Convert the original HOUND URDF to a floating-base MuJoCo model."""

from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco


def build_hound_xml(urdf_path: Path) -> str:
    """Build robot MJCF in memory, preserving the source URDF."""
    urdf_path = urdf_path.resolve()
    root = ET.parse(urdf_path).getroot()

    settings = root.find("mujoco")
    if settings is None:
        settings = ET.SubElement(root, "mujoco")

    compiler = settings.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(settings, "compiler")

    compiler.set("meshdir", urdf_path.parent.as_posix())
    compiler.set("discardvisual", "false")
    compiler.set("fusestatic", "false")

    spec = mujoco.MjSpec.from_string(
        ET.tostring(root, encoding="unicode")
    )

    trunk = spec.body("trunk")
    trunk.add_freejoint(name="floating_base")
    trunk.pos = [0, 0, 0.9]
    spec.compile()

    robot_xml = ET.fromstring(spec.to_xml())

    # The world XML supplies the mesh directory when including this robot.
    robot_xml.find("compiler").attrib.pop("meshdir", None)

    ET.indent(robot_xml, space="  ")
    return ET.tostring(robot_xml, encoding="unicode") + "\n"


def main():
    # This script lives in project/src/utils/.
    project_dir = Path(__file__).resolve().parents[1]
    model_dir = project_dir / "models" / "hound1"
    urdf_path = model_dir / "HoundOne.urdf"
    output_path = model_dir / "hound.xml"

    # Running this script regenerates and overwrites hound.xml.
    output_path.write_text(build_hound_xml(urdf_path), encoding="utf-8")
    print(f"Created: {output_path}")


if __name__ == "__main__":
    main()