from dataclasses import dataclass, field


@dataclass
class TaskState:
    state: str = "IDLE"
    command_id: str = ""
    current_target: str | None = None
    awaiting_confirmation: bool = False
    ready_for_grasp: bool = False
    detail: str = "等待指令"
    candidate_ids: list[str] = field(default_factory=list)
    generation: int = 0
    stage: str = ""
    progress: float = 0.0
    task_active: bool = False
    result_path: str = ""
    video_path: str = ""
    book_center_world: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    book_center_error_m: float = 0.0
    policy_profile: str = ""

    def select(self, command_id, target_id):
        self.generation += 1
        self.policy_profile = ""
        self.state = "MOVING_TO_TARGET"
        self.command_id = command_id
        self.current_target = target_id
        self.awaiting_confirmation = False
        self.ready_for_grasp = False
        self.candidate_ids = []
        self.detail = "正在移动到预抓取位置"
        self.task_active = True
        return self.generation

    def select_task(self, command_id, target_id, policy_profile=""):
        generation = self.select(command_id, target_id)
        self.state = "EXECUTING_TASK"
        self.policy_profile = policy_profile
        self.stage = "initializing"
        self.progress = 0.0
        self.result_path = ""
        self.video_path = ""
        self.detail = "正在启动模型控制专家"
        return generation

    def finish_motion(self, generation, success, detail):
        if generation != self.generation:
            return False
        self.state = "AWAITING_CONFIRMATION" if success else "ERROR"
        self.awaiting_confirmation = success
        self.ready_for_grasp = False
        self.task_active = False
        self.detail = detail
        return True

    def finish_task(self, generation, success, detail):
        if generation != self.generation:
            return False
        self.state = "SUCCEEDED" if success else "ERROR"
        self.awaiting_confirmation = False
        self.ready_for_grasp = False
        self.task_active = False
        self.progress = 1.0 if success else self.progress
        self.detail = detail
        return True

    def confirm(self, command_id, target_id):
        if not self.awaiting_confirmation or self.state != "AWAITING_CONFIRMATION":
            return False, "机械臂尚未到达待确认目标"
        if not target_id or target_id != self.current_target:
            return False, f"确认目标必须等于当前目标 {self.current_target}"
        self.command_id = command_id
        self.state = "CONFIRMED"
        self.awaiting_confirmation = False
        self.ready_for_grasp = True
        self.detail = "目标已确认，允许 VLA 底层策略抓取"
        return True, self.detail

    def clarify(self, command_id, candidate_ids, reason):
        if not candidate_ids:
            return False, "歧义指令必须包含 candidate_ids"
        self.command_id = command_id
        self.ready_for_grasp = False
        if self.state == "CONFIRMED":
            self.state = "IDLE"
            self.current_target = None
            self.awaiting_confirmation = False
        self.candidate_ids = list(candidate_ids)
        self.detail = reason or "目标不唯一，请进一步说明"
        return True, self.detail

    def reset(self, command_id):
        self.generation += 1
        self.state = "IDLE"
        self.command_id = command_id
        self.current_target = None
        self.awaiting_confirmation = False
        self.ready_for_grasp = False
        self.task_active = False
        self.stage = ""
        self.progress = 0.0
        self.result_path = ""
        self.video_path = ""
        self.book_center_error_m = 0.0
        self.book_center_world = [0.0, 0.0, 0.0]
        self.policy_profile = ""
        self.candidate_ids = []
        self.detail = "已取消当前目标，确认前抓取资格已撤销"

    def snapshot(self):
        return {
            "command_id": self.command_id,
            "state": self.state,
            "current_target": self.current_target or "",
            "awaiting_confirmation": self.awaiting_confirmation,
            "ready_for_grasp": self.ready_for_grasp,
            "detail": self.detail,
            "candidate_ids": list(self.candidate_ids),
            "stage": self.stage,
            "progress": self.progress,
            "task_active": self.task_active,
            "result_path": self.result_path,
            "video_path": self.video_path,
            "book_center_error_m": self.book_center_error_m,
            "policy_profile": self.policy_profile,
        }
