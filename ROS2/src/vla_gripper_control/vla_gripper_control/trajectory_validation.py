import math


def validate_trajectory(joint_names, points, allowed_joints, joint_limits):
    if not joint_names or len(set(joint_names)) != len(joint_names):
        return "关节名称不能为空或重复"
    unknown = set(joint_names) - set(allowed_joints)
    if unknown:
        return f"包含未授权关节: {sorted(unknown)}"
    if not points:
        return "轨迹至少需要一个路径点"
    previous_time = 0.0
    for index, (positions, time_from_start) in enumerate(points):
        if len(positions) != len(joint_names):
            return f"路径点 {index} 的位置维度与关节名称不一致"
        if not all(math.isfinite(value) for value in positions):
            return f"路径点 {index} 含非有限位置"
        if not math.isfinite(time_from_start) or time_from_start < previous_time:
            return "轨迹时间必须有限且单调不减"
        if index == 0 and time_from_start < 0.0:
            return "轨迹起始时间不能为负"
        previous_time = time_from_start
        for name, value in zip(joint_names, positions):
            if name in joint_limits:
                lower, upper = joint_limits[name]
                if not lower <= value <= upper:
                    return f"{name} 位置 {value:.6g} 超出限位 [{lower}, {upper}]"
    if previous_time <= 0.0:
        return "轨迹末端时间必须大于零"
    return None
