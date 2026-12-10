"""
3×3 网格 Q-Learning 基础实验（对应作业“任务1 复现课堂中的 3×3 网格实验”）

环境规则（与 5×5 实验保持一致）：
    地图：3×3，行、列编号均从 0 开始，行号向下递增，列号向右递增
    起点：(0, 0)
    目标：(2, 2)
    障碍：(1, 1)
    动作：0 上、1 下、2 左、3 右
    奖励：普通移动 -0.01；撞障碍或越界留在原地，-0.1；
          到达目标 +1.0 并终止（该步不再叠加普通移动奖励）
    步数：每回合最多 100 步，超时截断并重置环境（碰撞也计一步）
    其他：Q 表跨回合保留，只在训练开始时初始化一次

运行：python Q_learning_3x3.py
"""

import numpy as np


class GridWorld3x3:
    """3×3 网格环境"""

    # 动作：上、下、左、右
    actions = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}

    def __init__(self, obstacles=((1, 1),), start=(0, 0), goal=(2, 2), max_steps=100):
        self.size = 3
        self.obstacles = set(obstacles)
        self.start = start
        self.goal = goal
        self.max_steps = max_steps
        self.position = start
        self.steps = 0

    # 编码：二维坐标 -> 一维状态编号
    def encode(self, position):
        row, col = position
        return row * self.size + col

    # 解码：一维状态编号 -> 二维坐标
    def decode(self, state):
        return divmod(state, self.size)

    # 重置环境（Q 表由智能体保存，不受 reset 影响）
    def reset(self):
        self.position = self.start
        self.steps = 0
        return self.encode(self.position)

    # 执行动作
    def step(self, action):
        if action not in self.actions:
            raise ValueError("无效动作")

        self.steps += 1
        row, col = self.position
        dr, dc = self.actions[action]
        next_position = (row + dr, col + dc)

        terminated = False
        truncated = False

        outside = not (
            0 <= next_position[0] < self.size
            and 0 <= next_position[1] < self.size
        )

        # 越界或撞障碍：留在原地
        if outside or next_position in self.obstacles:
            reward = -0.1
        # 到达目标
        elif next_position == self.goal:
            reward = 1.0
            terminated = True
            self.position = next_position
        # 普通移动
        else:
            reward = -0.01
            self.position = next_position

        if not terminated and self.steps >= self.max_steps:
            truncated = True

        return self.encode(self.position), reward, terminated, truncated


class QLearningAgent:
    """表格型 Q-Learning 智能体（9 个状态 × 4 个动作）"""

    def __init__(self, state_size=9, action_size=4, alpha=0.1, gamma=0.95,
                 epsilon=0.1, seed=None):
        self.state_size = state_size
        self.action_size = action_size
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)
        self.Q = np.zeros((state_size, action_size), dtype=float)

    # ε-greedy 选动作：以 ε 概率随机探索；否则选 Q 值最大的动作，并列时随机取
    def choose_action(self, state):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.action_size))
        q_values = self.Q[state]
        best_actions = np.flatnonzero(q_values == q_values.max())
        return int(self.rng.choice(best_actions))

    # Q 值更新：真正终止时目标为 r，截断/其他情况保留自举项
    def update(self, state, action, reward, next_state, terminated):
        if terminated:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.Q[next_state])
        self.Q[state, action] += self.alpha * (target - self.Q[state, action])


def train(env, agent, episodes, report_every=100):
    """训练指定回合数，返回每回合是否成功的列表"""
    success_flags = []
    episode_returns = []

    for episode in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0.0
        terminated = truncated = False

        while True:
            action = agent.choose_action(state)
            next_state, reward, terminated, truncated = env.step(action)
            agent.update(state, action, reward, next_state, terminated)
            total_reward += reward
            state = next_state
            if terminated or truncated:
                break

        success_flags.append(terminated)
        episode_returns.append(total_reward)

        if report_every and episode % report_every == 0:
            recent_success = success_flags[-report_every:]
            recent_returns = episode_returns[-report_every:]
            rate = sum(recent_success) / len(recent_success)
            avg_return = sum(recent_returns) / len(recent_returns)
            print(
                f"[{episode:4d}/{episodes}] "
                f"最近 {report_every} 回合成功率 {rate:.0%} | "
                f"平均回报 {avg_return:+.3f}"
            )

    return success_flags, episode_returns


def show_q_table(agent, env):
    """逐状态打印 Q 表"""
    print("\n最终 Q 表（状态编码 = 行×3＋列；动作顺序：上、下、左、右）")
    for state in range(agent.state_size):
        row, col = env.decode(state)
        mark = "（障碍，不参与决策）" if (row, col) in env.obstacles else ""
        values = "  ".join(
            f"{name} {agent.Q[state, a]:+.4f}"
            for a, name in enumerate(["上", "下", "左", "右"])
        )
        print(f"状态 {state} ({row},{col}){mark}：{values}")


def greedy_path(env, agent):
    """按学到的 Q 表贪心走一遍（不探索、不更新），返回轨迹与结果"""
    state = env.reset()
    path = [env.position]
    seen = {state}
    total_reward = 0.0
    terminated = truncated = loop = False
    steps = 0

    while steps < env.max_steps:
        # 并列最大时按 上、下、左、右 的顺序取第一个
        action = int(np.argmax(agent.Q[state]))
        next_state, reward, terminated, truncated = env.step(action)
        total_reward += reward
        state = next_state
        steps += 1

        # 贪心策略陷入循环（原地碰撞或往返走动）
        if state in seen:
            loop = True
            break
        seen.add(state)
        path.append(env.position)

        if terminated or truncated:
            break

    return path, steps, total_reward, terminated, truncated, loop


def main():
    episodes = 1000
    env = GridWorld3x3(obstacles=((1, 1),), start=(0, 0), goal=(2, 2), max_steps=100)
    agent = QLearningAgent(
        state_size=9,
        action_size=4,
        alpha=0.1,
        gamma=0.95,
        epsilon=0.1,
        seed=1,
    )

    print("=" * 52)
    print("3×3 网格 Q-Learning 基础实验")
    print("=" * 52)
    print("起点 (0, 0) | 目标 (2, 2) | 障碍 (1, 1)")
    print("动作：0 上 / 1 下 / 2 左 / 3 右")
    print("奖励：普通移动 -0.01，碰撞或越界 -0.1，到达目标 +1.0（终止）")
    print("参数：α = 0.1，γ = 0.95，ε = 0.1，每回合最多 100 步")
    print("Q 表：9×4，训练开始前初始化为全 0，跨回合保留\n")

    success_flags, _ = train(env, agent, episodes)

    success_rate = sum(success_flags) / len(success_flags)
    print(
        f"\n训练完成：共 {episodes} 回合，"
        f"成功 {sum(success_flags)} 回合，成功率 {success_rate:.1%}"
    )

    show_q_table(agent, env)

    updated = int(np.count_nonzero(agent.Q))
    total = agent.Q.size
    print(f"\nQ 表被更新过的表项：{updated}/{total}（障碍 (1,1) 的 4 个表项不参与决策）")

    print("\n从 (0, 0) 出发的最终贪心轨迹：")
    path, steps, total_reward, terminated, truncated, loop = greedy_path(env, agent)
    print(" → ".join(f"({row},{col})" for row, col in path))
    print(f"步数 {steps}，累计回报 {total_reward:+.2f}", end="，")
    if terminated:
        print("结果：到达目标 (2, 2)")
    elif loop:
        print("结果：失败（贪心策略陷入循环）")
    else:
        print("结果：失败（超过 100 步）")


if __name__ == "__main__":
    main()
