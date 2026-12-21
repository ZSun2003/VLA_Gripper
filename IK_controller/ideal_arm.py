import numpy as np

from IK_controller.Manual_Ctrl import EXPECTED_JOINTS
from IK_controller.Workspace_Scan import joint_motion


def set_ideal_world_pose(prim, pose, usd_modules):
    parent = prim.GetParent()
    parent_world = np.eye(4)
    if parent and not parent.IsPseudoRoot():
        parent_world = np.array(
            usd_modules["UsdGeom"].Xformable(parent).ComputeLocalToWorldTransform(
                usd_modules["Usd"].TimeCode.Default()
            ),
            dtype=float,
        ).T
    local = np.linalg.inv(parent_world) @ np.asarray(pose, dtype=float)
    matrix = usd_modules["Gf"].Matrix4d(*[float(value) for value in local.T.reshape(-1)])
    xformable = usd_modules["UsdGeom"].Xformable(prim)
    xformable.ClearXformOpOrder()
    operation = xformable.AddTransformOp()
    operation.Set(matrix, usd_modules["Usd"].TimeCode.Default())
    xformable.SetXformOpOrder([operation])


class IdealArticulationView:
    def __init__(self):
        self._physics_view = None

    def set_gains(self, **_kwargs):
        return None


class IdealArm:
    def __init__(self, *, kinematics, prims, joint_prims, base_world, usd_modules):
        self._kinematics = kinematics
        self._prims = prims
        self._joint_prims = joint_prims
        self._base_world = np.asarray(base_world, dtype=float)
        self._gf = usd_modules["Gf"]
        self._usd = usd_modules["Usd"]
        self._usd_geom = usd_modules["UsdGeom"]
        self._usd_physics = usd_modules["UsdPhysics"]
        self.dof_names = list(EXPECTED_JOINTS)
        self.num_dof = len(self.dof_names)
        self._positions = np.zeros(self.num_dof)
        self._velocities = np.zeros(self.num_dof)
        self._articulation_view = IdealArticulationView()
        self._disable_dynamic_arm()
        self._write_transforms()

    def _disable_dynamic_arm(self):
        root = self._prims["base"]
        if root.HasAPI(self._usd_physics.ArticulationRootAPI):
            root.RemoveAPI(self._usd_physics.ArticulationRootAPI)
        for joint in self._joint_prims:
            self._usd_physics.Joint(joint).GetJointEnabledAttr().Set(False)
        for prim in self._prims.values():
            if prim.HasAPI(self._usd_physics.RigidBodyAPI):
                self._usd_physics.RigidBodyAPI(prim).CreateKinematicEnabledAttr().Set(True)

    def get_dof_index(self, name):
        return self.dof_names.index(name)

    def initialize(self, physics_sim_view=None):
        self._write_transforms()

    def disable_gravity(self):
        return None

    def get_joint_positions(self, joint_indices=None):
        if joint_indices is None:
            return self._positions.copy()
        return self._positions[np.asarray(joint_indices, dtype=int)].copy()

    def set_joint_positions(self, positions, joint_indices=None):
        values = np.asarray(positions, dtype=float)
        if joint_indices is None:
            if values.shape != (self.num_dof,):
                raise ValueError(f"Expected {self.num_dof} joint positions, got {values.shape}")
            self._positions[:] = values
        else:
            self._positions[np.asarray(joint_indices, dtype=int)] = values
        self._write_transforms()

    def get_joint_velocities(self, joint_indices=None):
        if joint_indices is None:
            return self._velocities.copy()
        return self._velocities[np.asarray(joint_indices, dtype=int)].copy()

    def set_joint_velocities(self, velocities, joint_indices=None):
        values = np.asarray(velocities, dtype=float)
        if joint_indices is None:
            if values.shape != (self.num_dof,):
                raise ValueError(f"Expected {self.num_dof} joint velocities, got {values.shape}")
            self._velocities[:] = values
        else:
            self._velocities[np.asarray(joint_indices, dtype=int)] = values

    def get_measured_joint_efforts(self):
        return np.zeros(self.num_dof)

    def _write_transforms(self):
        transforms = {"base": self._base_world}
        for joint in self._kinematics.ordered:
            value = self._positions[self.dof_names.index(joint["name"])] if joint["name"] in self.dof_names else 0.0
            parent = transforms[joint["parent"]]
            desired_world = parent @ joint["origin"] @ joint_motion(joint, np.array([value]))[0]
            local = np.linalg.inv(parent) @ desired_world
            matrix = self._gf.Matrix4d(*[float(value) for value in local.T.reshape(-1)])
            xformable = self._usd_geom.Xformable(self._prims[joint["child"]])
            xformable.ClearXformOpOrder()
            operation = xformable.AddTransformOp()
            operation.Set(matrix, self._usd.TimeCode.Default())
            xformable.SetXformOpOrder([operation])
            transforms[joint["child"]] = desired_world
