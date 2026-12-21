import numpy as np

from IK_controller.book_instructions import target_instruction

from VLA.task_semantics import DialogueState, get_object


def oft_instruction(objects, target_id):
    item = get_object(objects, target_id)
    if item["kind"] != "book":
        raise ValueError(f"当前高层目标不是书: {target_id}")
    return target_instruction(item)


def build_oft_observation(objects, target_id, primary_image, wrist_image, joint_state, physical_state=None, target_measurement=None, contact_forces=None):
    state = np.asarray(joint_state, dtype=np.float32)
    if state.shape not in ((8,), (14,)) or not np.isfinite(state).all():
        raise ValueError("joint_state 必须是有限的 8 维关节向量，或包含力向量的 14 维状态")
    if contact_forces is None and physical_state is not None:
        contact_forces = physical_state.get("finger_contact_force_vectors_world_n")
    if contact_forces is not None:
        forces = np.asarray(contact_forces, dtype=np.float32)
        if forces.shape != (2, 3) or not np.isfinite(forces).all():
            raise ValueError("contact_forces 必须是左右夹爪的 (2,3) 三维接触力向量，单位 N")
        if state.shape == (8,):
            state = np.concatenate((state, forces.ravel()))
        elif not np.allclose(state[8:], forces.ravel(), atol=1e-5, rtol=0.0):
            raise ValueError("14 维状态中的力向量与 contact_forces 不一致")
    if state.shape != (14,):
        raise ValueError("全力学控制需要 8 维关节状态和左右夹爪的 (2,3) 力向量")
    observation = {
        "full_image": primary_image,
        "wrist_image": wrist_image,
        "state": state,
        "task_description": oft_instruction(objects, target_id),
    }
    if physical_state is not None:
        observation["physical_state"] = physical_state
    item = get_object(objects, target_id)
    observation["scene_reference"] = {
        "width_m": item["width"],
        "depth_m": item["depth"],
        "height_m": item["height"],
        "mass_kg": item["mass"],
        "source": "scene_manifest_reference_not_control_fallback",
    }
    observation["target_measurement"] = target_measurement or {"status": "up_lidar_required_after_shelf_and_down_rgbd_alignment"}
    return observation


class HierarchicalPolicy:
    def __init__(self, objects):
        self.objects = objects
        self.dialogue = DialogueState()
        get_object(objects, "object_001")

    def apply(self, prediction):
        result = self.dialogue.apply(prediction)
        operation = result["op"]
        return {
            "operation": operation,
            "target_id": self.dialogue.current_target,
            "ready_for_oft": operation == "confirm_grasp",
        }

    def make_oft_observation(self, primary_image, wrist_image, joint_state, physical_state=None, target_measurement=None, contact_forces=None):
        if self.dialogue.confirmed_target is None:
            raise RuntimeError("用户确认前不能生成 OFT 抓取观察或执行抓取")
        return build_oft_observation(
            self.objects,
            self.dialogue.confirmed_target,
            primary_image,
            wrist_image,
            joint_state,
            physical_state=physical_state,
            target_measurement=target_measurement,
            contact_forces=contact_forces,
        )
