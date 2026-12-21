from types import SimpleNamespace

import numpy as np

from IK_controller.ideal_arm import IdealArm
from IK_controller.Workspace_Scan import joint_motion


class FingerDriveView:
    def __init__(self, owner):
        self.owner = owner

    def get_body_masses(self):
        return np.array([view.get_mass() for view in self.owner._finger_views.values()])

    def set_gains(self, kps, kds):
        for name in self.owner._finger_views:
            index = self.owner.get_dof_index(name + "_joint")
            self.owner._finger_gains[name] = (float(kps[index]), float(kds[index]))


class KinematicFingerView:
    def __init__(self, owner, name):
        self.owner = owner
        self.name = name
        self.prim_path = str(owner._prims[name].GetPath())
        self._rigid_prim_view = SimpleNamespace(initialized=True)

    def get_mass(self):
        return 0.0

    def get_world_pose(self):
        from Gripper_models.Run_HPC_Sensors import quaternion_from_rotation

        matrix = self.owner._world_pose(self.owner._prims[self.name])
        return matrix[:3, 3], quaternion_from_rotation(matrix[:3, :3])

    def set_world_pose(self, position, orientation):
        from scipy.spatial.transform import Rotation

        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat([
            float(orientation[1]), float(orientation[2]), float(orientation[3]), float(orientation[0]),
        ]).as_matrix()
        matrix[:3, 3] = np.asarray(position, dtype=float)
        self.owner._write_world_pose(self.owner._prims[self.name], matrix)


class LocalPhysicalArm(IdealArm):
    def __init__(self, *, kinematics, prims, joint_prims, base_world, usd_modules, kinematic_only=False):
        self._finger_links = {"finger_left", "finger_right"}
        self._finger_joint_names = ("finger_left_joint", "finger_right_joint")
        self._kinematic_only = bool(kinematic_only)
        self._finger_gains = {}
        self._transform_operations = {}
        super().__init__(
            kinematics=kinematics,
            prims=prims,
            joint_prims=joint_prims,
            base_world=base_world,
            usd_modules=usd_modules,
        )
        self._gripper_prim = self._prims["gripper"]
        self._create_detached_fingers()
        self._articulation_view = FingerDriveView(self)
        self._finger_gains = {name: (50000.0, 1000.0) for name in self._finger_views}

    def _disable_dynamic_arm(self):
        from pxr import PhysxSchema, Sdf

        super()._disable_dynamic_arm()
        base = self._prims["base"]
        schemas = Sdf.TokenListOp()
        schemas.deletedItems = ["PhysicsArticulationRootAPI", "NewtonArticulationRootAPI"]
        base.SetMetadata("apiSchemas", schemas)
        if base.HasAPI(self._usd_physics.ArticulationRootAPI):
            raise RuntimeError(f"无法移除底座的 articulation 根标记: {base.GetAppliedSchemas()}")
        self._usd_physics.RigidBodyAPI(base).CreateKinematicEnabledAttr().Set(True)
        PhysxSchema.PhysxRigidBodyAPI.Apply(base).CreateDisableGravityAttr().Set(True)
        for joint in base.GetStage().Traverse():
            if joint.GetName() == "world_to_base" and joint.IsA(self._usd_physics.Joint):
                self._usd_physics.Joint(joint).GetJointEnabledAttr().Set(False)
        for name in self._finger_links:
            prim = self._prims[name]
            self._usd_physics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr().Set(False)
            for child in prim.GetChildren():
                if child.HasAPI(self._usd_physics.CollisionAPI):
                    self._usd_physics.CollisionAPI(child).CreateCollisionEnabledAttr().Set(False)

    def _local_matrix(self, matrix):
        return self._gf.Matrix4d(*[float(value) for value in np.asarray(matrix).T.reshape(-1)])

    def _world_pose(self, prim):
        return np.array(
            self._usd_geom.Xformable(prim).ComputeLocalToWorldTransform(self._usd.TimeCode.Default()),
            dtype=float,
        ).T

    def _write_local_pose(self, prim, local):
        path = str(prim.GetPath())
        if path not in self._transform_operations:
            xformable = self._usd_geom.Xformable(prim)
            xformable.ClearXformOpOrder()
            self._transform_operations[path] = (
                xformable.AddTranslateOp(),
                xformable.AddOrientOp(),
                xformable.AddScaleOp(),
            )
        translate, orient, scale = self._transform_operations[path]
        matrix = self._local_matrix(local)
        rotation = matrix.ExtractRotationQuat()
        translate.Set(matrix.ExtractTranslation(), self._usd.TimeCode.Default())
        orient.Set(
            self._gf.Quatf(rotation.GetReal(), self._gf.Vec3f(rotation.GetImaginary())),
            self._usd.TimeCode.Default(),
        )
        scale.Set(self._gf.Vec3f(1.0), self._usd.TimeCode.Default())

    def _write_world_pose(self, prim, pose):
        parent = prim.GetParent()
        parent_world = np.eye(4) if parent.IsPseudoRoot() else self._world_pose(parent)
        self._write_local_pose(prim, np.linalg.inv(parent_world) @ np.asarray(pose))

    def _write_transforms(self):
        transforms = {"base": self._base_world}
        for joint in self._kinematics.ordered:
            value = self._positions[self.dof_names.index(joint["name"])] if joint["name"] in self.dof_names else 0.0
            parent = transforms[joint["parent"]]
            desired_world = parent @ joint["origin"] @ joint_motion(joint, np.array([value]))[0]
            child = joint["child"]
            transforms[child] = desired_world
            if child not in self._finger_links:
                self._write_local_pose(self._prims[child], np.linalg.inv(parent) @ desired_world)

    def _copy_collision(self, source, destination):
        from pxr import PhysxSchema, UsdShade

        cube = self._usd_geom.Cube.Define(source.GetStage(), str(destination))
        cube.GetSizeAttr().Set(self._usd_geom.Cube(source).GetSizeAttr().Get())
        destination = cube.GetPrim()
        source_xform = self._usd_geom.Xformable(source)
        destination_xform = self._usd_geom.Xformable(destination)
        for operation in source_xform.GetOrderedXformOps():
            kind = operation.GetOpType()
            precision = operation.GetPrecision()
            if kind == self._usd_geom.XformOp.TypeTranslate:
                copied = destination_xform.AddTranslateOp(precision)
            elif kind == self._usd_geom.XformOp.TypeOrient:
                copied = destination_xform.AddOrientOp(precision)
            elif kind == self._usd_geom.XformOp.TypeScale:
                copied = destination_xform.AddScaleOp(precision)
            else:
                raise RuntimeError(f"不支持的 finger 碰撞变换: {source.GetPath()} {kind}")
            copied.Set(operation.Get())
        self._usd_physics.CollisionAPI.Apply(destination).CreateCollisionEnabledAttr().Set(True)
        PhysxSchema.PhysxCollisionAPI.Apply(destination)
        UsdShade.MaterialBindingAPI.Apply(destination)
        for relationship in source.GetRelationships():
            if relationship.GetName().startswith("material:binding"):
                destination.CreateRelationship(relationship.GetName()).SetTargets(relationship.GetTargets())

    def _create_detached_fingers(self):
        from pxr import PhysxSchema
        from isaacsim.core.prims import SingleRigidPrim

        stage = self._gripper_prim.GetStage()
        container = self._usd_geom.Xform.Define(stage, "/World/local_physical_fingers")
        container_path = str(container.GetPath())
        self._finger_prims = {}
        self._finger_views = {}
        self._finger_drives = {}
        if self._kinematic_only:
            for name in sorted(self._finger_links):
                prim = self._prims[name]
                self._finger_prims[name] = prim
                self._finger_views[name] = KinematicFingerView(self, name)
            return
        source_joints = {joint.GetName(): joint for joint in self._joint_prims}
        for name in sorted(self._finger_links):
            source = self._prims[name]
            initial_world = self._world_pose(source)
            path = f"{container_path}/{name}"
            prim = self._usd_geom.Xform.Define(stage, path).GetPrim()
            self._usd_physics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr().Set(False)
            density = self._usd_physics.MassAPI(source).GetDensityAttr().Get()
            self._usd_physics.MassAPI.Apply(prim).CreateDensityAttr().Set(density or 1200.0)
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr().Set(self._kinematic_only)
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)
            for child in source.GetChildren():
                if child.HasAPI(self._usd_physics.CollisionAPI):
                    self._copy_collision(child, prim.GetPath().AppendChild(child.GetName()))
            self._write_world_pose(prim, initial_world)
            self._finger_prims[name] = prim
            self._finger_views[name] = SingleRigidPrim(
                prim_path=path,
                name=f"local_physical_{name}",
            )
            source_joint = source_joints[name + "_joint"]
            joint_path = f"{container_path}/{name}_joint"
            joint = self._usd_physics.PrismaticJoint.Define(stage, joint_path)
            joint.CreateBody0Rel().SetTargets([self._gripper_prim.GetPath()])
            joint.CreateBody1Rel().SetTargets([prim.GetPath()])
            for attribute in (
                "physics:localPos0", "physics:localRot0", "physics:localPos1", "physics:localRot1",
                "physics:axis", "physics:lowerLimit", "physics:upperLimit",
            ):
                joint.GetPrim().CreateAttribute(attribute, source_joint.GetAttribute(attribute).GetTypeName()).Set(
                    source_joint.GetAttribute(attribute).Get()
                )
            joint.GetJointEnabledAttr().Set(True)
            self._finger_drives[name + "_joint"] = self._usd_physics.DriveAPI.Apply(joint.GetPrim(), "linear")
            self._usd_physics.FilteredPairsAPI.Apply(self._gripper_prim).CreateFilteredPairsRel().AddTarget(prim.GetPath())

    def finger_prim(self, name):
        return self._finger_prims[name]

    def add_to_scene(self, scene):
        if self._kinematic_only:
            return
        for view in self._finger_views.values():
            scene.add(view)

    def initialize(self, physics_sim_view=None):
        super().initialize(physics_sim_view)
        for view in self._finger_views.values():
            if not view._rigid_prim_view.initialized:
                view.initialize(physics_sim_view)

    def set_kinematic_only(self, enabled):
        from pxr import PhysxSchema

        self._kinematic_only = bool(enabled)
        for prim in self._finger_prims.values():
            self._usd_physics.RigidBodyAPI(prim).CreateKinematicEnabledAttr().Set(self._kinematic_only)
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr().Set(self._kinematic_only)

    def disable_gravity(self):
        from pxr import PhysxSchema

        for prim in self._finger_prims.values():
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr().Set(self._kinematic_only)

    def sync_finger_visuals(self):
        for name, view in self._finger_views.items():
            if not view._rigid_prim_view.initialized:
                continue
            position, orientation = view.get_world_pose()
            rotation = self._gf.Rotation(self._gf.Quatd(
                float(orientation[0]), self._gf.Vec3d(*[float(value) for value in orientation[1:]])
            ))
            matrix = self._gf.Matrix4d(rotation, self._gf.Vec3d(*[float(value) for value in position]))
            self._write_world_pose(self._prims[name], np.array(matrix, dtype=float).T)

    def _drive_fingers(self):
        if self._kinematic_only:
            from Gripper_models.Run_HPC_Sensors import quaternion_from_rotation

            for name, view in self._finger_views.items():
                joint = self._kinematics.joints[name + "_joint"]
                index = self.get_dof_index(name + "_joint")
                world = self._gripper_world() @ joint["origin"] @ joint_motion(joint, np.array([self._positions[index]]))[0]
                view.set_world_pose(
                    position=world[:3, 3],
                    orientation=quaternion_from_rotation(world[:3, :3]),
                )
            return
        for name, drive in self._finger_drives.items():
            link = name.removesuffix("_joint")
            index = self.get_dof_index(name)
            stiffness, damping = self._finger_gains[link]
            drive.CreateTypeAttr().Set("force")
            drive.CreateTargetPositionAttr().Set(float(self._positions[index]))
            drive.CreateTargetVelocityAttr().Set(float(self._velocities[index]))
            drive.CreateStiffnessAttr().Set(stiffness)
            drive.CreateDampingAttr().Set(damping)
            drive.CreateMaxForceAttr().Set(1000.0)

    def apply_action(self, action):
        positions = np.asarray(action.joint_positions, dtype=float)
        velocities = (
            np.zeros(self.num_dof, dtype=float)
            if action.joint_velocities is None
            else np.asarray(action.joint_velocities, dtype=float)
        )
        self._velocities[:] = velocities
        super().set_joint_positions(positions)
        self._drive_fingers()

    def set_joint_positions(self, positions, joint_indices=None):
        super().set_joint_positions(positions, joint_indices)
        self._drive_fingers()

    def set_joint_velocities(self, velocities, joint_indices=None):
        super().set_joint_velocities(velocities, joint_indices)
        if self._kinematic_only:
            return
        for name, view in self._finger_views.items():
            if view._rigid_prim_view.initialized:
                joint = self._kinematics.joints[name + "_joint"]
                world = self._gripper_world() @ joint["origin"]
                axis = world[:3, :3] @ joint["axis"]
                axis /= max(np.linalg.norm(axis), 1e-12)
                view.set_linear_velocity(axis * self._velocities[self.get_dof_index(name + "_joint")])
                view.set_angular_velocity(np.zeros(3))

    def _gripper_world(self):
        return self._world_pose(self._gripper_prim)

    def _joint_pose(self, name):
        joint = self._kinematics.joints[name + "_joint"]
        world = self._gripper_world() @ joint["origin"]
        axis = world[:3, :3] @ joint["axis"]
        axis /= max(np.linalg.norm(axis), 1e-12)
        position, _ = self._finger_views[name].get_world_pose()
        return float((position - world[:3, 3]) @ axis)

    def get_joint_positions(self, joint_indices=None):
        positions = self._positions.copy()
        for name, view in self._finger_views.items():
            if view._rigid_prim_view.initialized:
                positions[self.get_dof_index(name + "_joint")] = self._joint_pose(name)
        if joint_indices is not None:
            return positions[np.asarray(joint_indices, dtype=int)]
        return positions

    def get_joint_velocities(self, joint_indices=None):
        velocities = self._velocities.copy()
        if self._kinematic_only:
            if joint_indices is not None:
                return velocities[np.asarray(joint_indices, dtype=int)]
            return velocities
        for name, view in self._finger_views.items():
            if view._rigid_prim_view.initialized:
                joint = self._kinematics.joints[name + "_joint"]
                world = self._gripper_world() @ joint["origin"]
                axis = world[:3, :3] @ joint["axis"]
                axis /= max(np.linalg.norm(axis), 1e-12)
                velocities[self.get_dof_index(name + "_joint")] = float(view.get_linear_velocity() @ axis)
        if joint_indices is not None:
            return velocities[np.asarray(joint_indices, dtype=int)]
        return velocities

    def get_measured_joint_efforts(self):
        if self._kinematic_only:
            return np.zeros(self.num_dof, dtype=float)
        efforts = np.zeros(self.num_dof, dtype=float)
        for name in self._finger_views:
            index = self.get_dof_index(name + "_joint")
            stiffness, damping = self._finger_gains[name]
            position = self._joint_pose(name) if self._finger_views[name]._rigid_prim_view.initialized else self._positions[index]
            actual_velocity = (
                float(self.get_joint_velocities([index])[0])
                if self._finger_views[name]._rigid_prim_view.initialized
                else self._velocities[index]
            )
            efforts[index] = stiffness * (self._positions[index] - position) + damping * (
                self._velocities[index] - actual_velocity
            )
        return efforts
