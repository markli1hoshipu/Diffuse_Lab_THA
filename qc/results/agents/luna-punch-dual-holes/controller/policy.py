import numpy as np

DOWN = (0.5, -0.5, 0.5, 0.5)
KEYS = ((-0.260, 0.075), (0.263, 0.075))

class Policy:
    def reset(self, info):
        self.prev_depth = None
        self.seen_motion = [False, False]
        self.quiet = [0, 0]
        self.press_until = [-1, -1]
        self.release_until = [-1, -1]
        self.count = [0, 0]

    def act(self, obs):
        step = int(obs['step'])
        depth = obs['cameras']['head_camera']['depth']
        moved = [0, 0]
        if self.prev_depth is not None:
            delta = np.abs(depth - self.prev_depth)
            for i, (x0, x1) in enumerate(((5, 145), (175, 315))):
                moved[i] = int(np.count_nonzero(delta[130:170, x0:x1] > 0.002))
        self.prev_depth = depth.copy()

        # The belts start after roughly 67 actions. Arm motion begins in advance.
        for i in range(2):
            if step < 68:
                continue
            if moved[i] >= 5:
                self.seen_motion[i] = True
                self.quiet[i] = 0
            elif self.seen_motion[i]:
                self.quiet[i] += 1
                if self.quiet[i] == 2 and step >= self.release_until[i]:
                    # A moving belt has just entered its card dwell.
                    self.count[i] += 1
                    self.press_until[i] = step + 2
                    self.release_until[i] = step + 4
                    self.quiet[i] = 3

        action = []
        for i, (x, y) in enumerate(KEYS):
            z = 0.96
            if self.press_until[i] >= step:
                z = 0.82
            action.extend((x, y, z, *DOWN, 1.0))
        return {'type': 'ee', 'action': action}
