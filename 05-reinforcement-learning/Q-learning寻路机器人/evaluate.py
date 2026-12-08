import numpy as np
from Environment import GridWorld


def evaluate_single_start(env, q_table, start, max_steps=None):
    """从指定起点运行一次贪心评估（关闭探索与学习）。"""
    if max_steps is None:
        max_steps = env.max_steps

    state = env.reset(start=start)
    episode_return = 0.0
    episode_length = 0
    path = [start]
    visited_states = {state}
    success = False
    fail_reason = None

    while episode_length < max_steps:
        # 评估时按 0(上)、1(下)、2(左)、3(右) 顺序打破并列最大值
        action = int(np.argmax(q_table[state]))
        next_state, reward, terminated, truncated = env.step(action)

        episode_return += reward
        episode_length += 1
        path.append(env.decode(next_state))

        if terminated:
            success = True
            break

        if next_state in visited_states:
            fail_reason = "loop"
            break

        if truncated or episode_length >= max_steps:
            fail_reason = "timeout"
            break

        visited_states.add(next_state)
        state = next_state

    return {
        "start": start,
        "success": success,
        "fail_reason": fail_reason,
        "return": float(episode_return),
        "length": episode_length,
        "path": path,
    }


def evaluate_agent(agent, seed=100, max_steps=100):
    """
    在独立评估环境中依次从五个规定起点测试智能体，不修改训练环境与 Q 表。

    返回:
        results: 每个起点的详细测试结果列表
        success_rate: 成功率（float）
        average_return: 五次评估的平均累计回报（float，包含失败情况）
        average_length: 成功轨迹的平均步数（float）；无成功轨迹时为 None
    """
    env = GridWorld(seed=seed)
    q_table = agent.Q.copy()

    results = []
    success_count = 0
    total_returns = []
    successful_lengths = []

    for start in env.start_positions:
        res = evaluate_single_start(env, q_table, start, max_steps=max_steps)
        results.append(res)
        total_returns.append(res["return"])
        if res["success"]:
            success_count += 1
            successful_lengths.append(res["length"])

    success_rate = success_count / len(env.start_positions)
    average_return = float(np.mean(total_returns))
    average_length = float(np.mean(successful_lengths)) if successful_lengths else None

    return results, success_rate, average_return, average_length


def format_evaluation_summary(success_rate, average_return, average_length):
    """格式化单行评估摘要，便于训练过程中紧凑打印。"""
    length_text = "无" if average_length is None else f"{average_length:.2f}"
    return (
        f"成功率：{success_rate:.2f} | "
        f"平均回报：{average_return:.4f} | "
        f"成功路径平均长度：{length_text}"
    )


def print_evaluation(results, success_rate, average_return, average_length, verbose=True):
    """打印评估结果；verbose=True 时同时输出每个起点的详细轨迹。"""
    if verbose:
        print("\n========== 评估结果 ==========")
        for res in results:
            status = "成功" if res["success"] else f"失败({res['fail_reason']})"
            print(
                f"起点：{res['start']} | 结果：{status} | "
                f"累计回报：{res['return']:.4f} | 步数：{res['length']}"
            )
            print(f"  路径：{res['path']}")

    print("---------- 总体指标 ----------")
    print(format_evaluation_summary(success_rate, average_return, average_length))
