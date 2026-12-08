from Environment import GridWorld
from Q_Learning import QLearningAgent

def train_agent(
    epsilon=0.1,
    total_steps=30000,
    seed=0
):
    env=GridWorld(seed=seed)
    agent=QLearningAgent(
        state_size=25,
        action_size=4,
        alpha=0.1,
        gamma=0.95,
        epsilon=epsilon,
        seed=seed+1
    )
    steps=0
    episode_count=0
    success_count=0
    state=env.reset()
    while steps<total_steps:
        action=agent.choose_action(state)
        next_state,reward,terminated,truncated=env.step(action)
        agent.update_Q(
            state=state,
            action=action,
            reward=reward, 
            next_state=next_state, 
            terminated=terminated
        )
        state=next_state
        steps+=1
        if terminated or truncated:
            episode_count+=1
            if terminated:
                success_count+=1
            state=env.reset()

        if steps % 1000 == 0:
            print(
                f"训练步数：{steps}/{total_steps} | "
                f"已完成回合：{episode_count} | "
                f"成功回合：{success_count}"
            )

    # ==================================
    # 6. 训练结束，输出结果
    # ==================================

    print("\n========== 训练结束 ==========")

    print("总训练步数：", steps)

    print("完成回合数：", episode_count)

    print("成功回合数：", success_count)

    print("最终 Q 表：")

    print(agent.Q)

    # 返回训练完成的智能体
    return agent


if __name__ == "__main__":
    # 先进行一次基础训练
    agent = train_agent(
        epsilon=0.1,
        total_steps=30000,
        seed=0
    )
