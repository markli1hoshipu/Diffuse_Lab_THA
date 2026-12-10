"""Controller skeleton: holds both arms still. Replace it with your controller.

See the task instructions for the observation and action formats.
"""


class Policy:
    def reset(self, info):
        self.info = info

    def act(self, obs):
        q = obs["qpos"]
        action = list(q["left_arm"]) + [q["left_gripper"]] + list(q["right_arm"]) + [q["right_gripper"]]
        return {"type": "qpos", "action": action}
