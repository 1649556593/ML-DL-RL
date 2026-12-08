import csv
import os
import numpy as np

from Environment import GridWorld
from Q_Learning import QLearningAgent
from evaluate import evaluate_agent, format_evaluation_summary


def train_single_run(
    epsilon,
    seed,
    total_steps=30000,
    eval_interval=1000,
    alpha=0.1,
    gamma=0.95,
    verbose=True,
):
    """执行单次 (epsilon, seed) 训练，并按固定间隔进行独立评估。"""
    env = GridWorld(seed=seed)
    agent = QLearningAgent(
        state_size=env.size * env.size,
        action_size=len(env.actions),
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        seed=seed + 1000,  # 与环境使用独立随机流，避免不同种子间相互重叠
    )

    state = env.reset()
    steps = 0
    episode_count = 0
    success_count = 0
    records = []
    early_records = []
    final_eval_results = None

    if verbose:
        print(f"\n========== 开始训练 | ε={epsilon} | seed={seed} ==========")

    # 记录第 0 步（训练前）的初始评估，仅用于前期收敛放大图，不影响主评估表
    _, init_sr, init_ret, init_len = evaluate_agent(agent=agent, seed=100)
    early_records.append({
        "epsilon": epsilon,
        "seed": seed,
        "step": 0,
        "train_episodes": 0,
        "train_successes": 0,
        "success_rate": round(init_sr, 4),
        "average_return": round(init_ret, 6),
        "average_length": "" if init_len is None else round(init_len, 4),
    })

    while steps < total_steps:
        action = agent.choose_action(state)
        next_state, reward, terminated, truncated = env.step(action)

        # 只有真正到达目标 (terminated=True) 时截断未来项；超时截断按非终止更新
        agent.update_Q(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            terminated=terminated,
        )

        state = next_state
        steps += 1

        if terminated or truncated:
            episode_count += 1
            if terminated:
                success_count += 1
            state = env.reset()

        if steps <= 1000 and steps % 50 == 0:
            _, early_sr, early_ret, early_len = evaluate_agent(agent=agent, seed=100)
            early_records.append({
                "epsilon": epsilon,
                "seed": seed,
                "step": steps,
                "train_episodes": episode_count,
                "train_successes": success_count,
                "success_rate": round(early_sr, 4),
                "average_return": round(early_ret, 6),
                "average_length": "" if early_len is None else round(early_len, 4),
            })

        if steps % eval_interval == 0:
            results, success_rate, average_return, average_length = evaluate_agent(
                agent=agent, seed=100
            )
            final_eval_results = results

            records.append({
                "epsilon": epsilon,
                "seed": seed,
                "step": steps,
                "train_episodes": episode_count,
                "train_successes": success_count,
                "success_rate": round(success_rate, 4),
                "average_return": round(average_return, 6),
                "average_length": "" if average_length is None else round(average_length, 4),
            })

            if verbose:
                summary = format_evaluation_summary(
                    success_rate, average_return, average_length
                )
                print(
                    f"步数 {steps:5d}/{total_steps} | "
                    f"训练回合 {episode_count:4d} (成功 {success_count:4d}) | "
                    f"{summary}"
                )

    return agent, records, early_records, final_eval_results


def save_records_to_csv(records, csv_path):
    #records为每1000次的记录
    """将所有运行的原始评估记录写入 CSV 文件。"""
    fieldnames = [
        "epsilon",
        "seed",
        "step",
        "train_episodes",
        "train_successes",
        "success_rate",
        "average_return",
        "average_length",
    ]
    with open(csv_path, mode="w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        #写入表头
        writer.writeheader()
        #写入内容
        writer.writerows(records)

def save_summary_to_csv(records, summary_csv_path):
    #汇总所有epsilon和seed训练中每1000次的success_rate, average_return, average_length
    """按 (epsilon, step) 汇总三个种子的均值和标准差，写入汇总 CSV。"""
    grouped = {}
    for row in records:
        key = (row["epsilon"], row["step"])
        grouped.setdefault(key, []).append(row)

    summary_rows = []
    for (epsilon, step) in sorted(grouped.keys()):
        rows = grouped[(epsilon, step)]
        sr_vals = [float(r["success_rate"]) for r in rows]
        ret_vals = [float(r["average_return"]) for r in rows]
        len_vals = [
            float(r["average_length"])
            for r in rows
            if r["average_length"] != ""
        ]

        summary_rows.append({
            "epsilon": epsilon,
            "step": step,
            "success_rate_mean": round(float(np.mean(sr_vals)), 4),
            "success_rate_std": round(float(np.std(sr_vals)), 4),
            "average_return_mean": round(float(np.mean(ret_vals)), 6),
            "average_return_std": round(float(np.std(ret_vals)), 6),
            "average_length_mean": round(float(np.mean(len_vals)), 4) if len_vals else "",
            "average_length_std": round(float(np.std(len_vals)), 4) if len_vals else "",
            "valid_length_seeds": len(len_vals),
        })

    fieldnames = [
        "epsilon",
        "step",
        "success_rate_mean",
        "success_rate_std",
        "average_return_mean",
        "average_return_std",
        "average_length_mean",
        "average_length_std",
        "valid_length_seeds",
    ]
    with open(summary_csv_path, mode="w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)


def contrast_train(
    epsilons=(0, 0.1, 0.3),
    seeds=(0, 1, 2),
    total_steps=30000,
    eval_interval=1000,
    output_dir=None,
    verbose=True,
):
    """执行完整对照实验，保存原始评估 CSV、汇总 CSV 以及各次训练的最终 Q 表。"""
    if output_dir is None:
        #获取文件路径 os.path.dirname去掉文件名获取目录路径os.path.abspath获取绝对路径
        base_dir = os.path.dirname(os.path.abspath(__file__))
        #os.path.join自动匹配分隔符拼接路径
        output_dir = os.path.join(base_dir, "results")
    
    q_table_dir = os.path.join(output_dir, "q_tables")
    os.makedirs(q_table_dir, exist_ok=True)

    all_records = []
    all_early_records = []

    for epsilon in epsilons:
        for seed in seeds:
            agent, run_records, run_early_records, _ = train_single_run(
                epsilon=epsilon,
                seed=seed,
                total_steps=total_steps,
                eval_interval=eval_interval,
                verbose=verbose,
            )
            all_records.extend(run_records)
            all_early_records.extend(run_early_records)

            # 保存最终 Q 表，方便后续直接画策略箭头图与路径图
            q_path = os.path.join(q_table_dir, f"Q_eps{epsilon}_seed{seed}.npy")
            np.save(q_path, agent.Q)

    raw_csv_path = os.path.join(output_dir, "evaluation_records.csv")
    summary_csv_path = os.path.join(output_dir, "evaluation_summary.csv")
    early_csv_path = os.path.join(output_dir, "early_evaluation_records.csv")

    save_records_to_csv(all_records, raw_csv_path)
    save_summary_to_csv(all_records, summary_csv_path)
    save_records_to_csv(all_early_records, early_csv_path)

    print("\n================ 对照实验完成 ================")
    print("原始评估数据已保存：", raw_csv_path)
    print("种子汇总数据已保存：", summary_csv_path)
    print("前期细粒度评估已保存：", early_csv_path)
    print("最终 Q 表已保存至：", q_table_dir)

    return all_records

if __name__ == "__main__":
    contrast_train(epsilons=(0, 0.1, 0.3), seeds=(0, 1, 2), total_steps=30000)
