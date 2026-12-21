from pathlib import Path
import sys
import runpy

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from IK_controller import vla_gripper_dataset_builder


source = Path(__file__).resolve().parent.parent / "VLA" / "source" / "openvla-oft" / "vla-scripts" / "finetune.py"
runpy.run_path(str(source), run_name="__main__")
