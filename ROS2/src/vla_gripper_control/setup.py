from pathlib import Path

from setuptools import find_packages, setup


package_name = "vla_gripper_control"
root = Path(__file__).parent

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=("test",)),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", [str(path) for path in (root / "launch").glob("*.launch.py")]),
        (f"share/{package_name}/config", [str(path) for path in (root / "config").glob("*") if path.is_file()]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="VLA Gripper",
    maintainer_email="user@example.com",
    description="Coordinate, trajectory and confirmed-target control for VLA Gripper",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "task_manager = vla_gripper_control.task_manager:main",
            "driver_coordinate = vla_gripper_control.driver_coordinate:main",
            "moveit_coordinate = vla_gripper_control.moveit_coordinate:main",
            "trajectory_bridge = vla_gripper_control.trajectory_bridge:main",
            "rgbd_target = vla_gripper_control.rgbd_target:main",
            "physical_state = vla_gripper_control.physical_state:main",
            "vla_command = vla_gripper_control.command_client:main",
            "move_coordinate = vla_gripper_control.coordinate_client:main",
            "expert_task_server = vla_gripper_control.expert_task_server:main",
            "model_frames = vla_gripper_control.model_frames:main",
        ],
    },
)
