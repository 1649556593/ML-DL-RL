import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from Environment import GridWorld
from evaluate import evaluate_single_start


# 配置中文字体，避免中文乱码与负号显示异常
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {
    0.0: "#1f77b4",
    0.1: "#ff7f0e",
    0.3: "#2ca02c",
}
LINESTYLES = {
    0.0: "-",
    0.1: "--",
    0.3: "-.",
}
MARKERS = {
    0.0: "o",
    0.1: "s",
    0.3: "^",
}


def load_records(csv_path):
    """读取评估 CSV 记录。"""
    records = []
    with open(csv_path, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append({
                "epsilon": float(row["epsilon"]),
                "seed": int(row["seed"]),
                "step": int(row["step"]),
                "success_rate": float(row["success_rate"]),
                "average_return": float(row["average_return"]),
                "average_length": (
                    None if row["average_length"] == "" else float(row["average_length"])
                ),
            })
    return records


def aggregate_metric(records, epsilons, metric_key):
    """按 (epsilon, step) 统计三个种子的均值、标准差、最小值与最大值。"""
    grouped = {eps: {} for eps in epsilons}
    for r in records:
        eps = r["epsilon"]
        if eps not in grouped:
            continue
        val = r[metric_key]
        grouped[eps].setdefault(r["step"], [])
        if val is not None:
            grouped[eps][r["step"]].append(val)

    stats = {}
    for eps in epsilons:
        steps = sorted(grouped[eps].keys())
        xs, means, stds, mins, maxs = [], [], [], [], []
        for s in steps:
            vals = grouped[eps][s]
            if not vals:
                continue
            xs.append(s)
            means.append(float(np.mean(vals)))
            stds.append(float(np.std(vals)))
            mins.append(float(np.min(vals)))
            maxs.append(float(np.max(vals)))
        stats[eps] = {
            "steps": np.array(xs),
            "mean": np.array(means),
            "std": np.array(stds),
            "min": np.array(mins),
            "max": np.array(maxs),
        }
    return stats


def plot_learning_curves(records, epsilons, save_path, title_prefix="5×5 网格 Q-Learning 学习曲线"):
    """绘制成功率、平均回报、成功路径长度随训练步数变化的均值与标准差曲线。"""
    metrics = [
        ("success_rate", "评估成功率", "成功率", (-0.05, 1.08)),
        ("average_return", "评估平均回报", "平均累计回报", None),
        ("average_length", "成功路径平均长度", "平均步数（仅统计成功轨迹）", None),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=200)

    for ax, (key, sub_title, ylabel, ylim) in zip(axes, metrics):
        stats = aggregate_metric(records, epsilons, key)
        for eps in epsilons:
            st = stats[eps]
            if len(st["steps"]) == 0:
                continue
            color = COLORS.get(eps, None)
            label = f"ε = {eps:g}"
            ax.plot(
                st["steps"],
                st["mean"],
                label=label,
                color=color,
                linestyle=LINESTYLES.get(eps, "-"),
                marker=MARKERS.get(eps, "o"),
                markersize=3.5,
                linewidth=2.0,
                alpha=0.9,
            )
            ax.fill_between(
                st["steps"],
                st["mean"] - st["std"],
                st["mean"] + st["std"],
                color=color,
                alpha=0.18,
            )

        ax.set_title(sub_title, fontsize=12, fontweight="bold")
        ax.set_xlabel("训练交互步数", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="best", frameon=True)

    fig.suptitle(f"{title_prefix}（3 个随机种子均值 ± 标准差）", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def draw_grid_base(ax, env):
    """绘制 5×5 网格底图，清晰标注障碍物、起点和目标。"""
    size = env.size
    ax.set_xlim(0, size)
    ax.set_ylim(size, 0)  # 行号从上往下增加
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(0.5, size, 1.0))
    ax.set_yticks(np.arange(0.5, size, 1.0))
    ax.set_xticklabels([str(c) for c in range(size)])
    ax.set_yticklabels([str(r) for r in range(size)])
    ax.set_xlabel("列号 (col)", fontsize=10)
    ax.set_ylabel("行号 (row)", fontsize=10)

    # 绘制每个格子的背景
    for r in range(size):
        for c in range(size):
            pos = (r, c)
            if pos in env.obstacles:
                facecolor = "#343a40"
            elif pos == env.goal:
                facecolor = "#d4edda"
            elif pos == (0, 0):
                facecolor = "#d1ecf1"
            elif pos in env.start_positions:
                facecolor = "#fff3cd"
            else:
                facecolor = "#ffffff"

            rect = Rectangle(
                (c, r), 1, 1, facecolor=facecolor, edgecolor="#adb5bd", linewidth=1.2
            )
            ax.add_patch(rect)

            if pos in env.obstacles:
                ax.text(
                    c + 0.5, r + 0.5, "障碍", ha="center", va="center",
                    color="white", fontsize=10, fontweight="bold"
                )
            elif pos == env.goal:
                ax.text(
                    c + 0.5, r + 0.5, "G\n目标", ha="center", va="center",
                    color="#155724", fontsize=10, fontweight="bold"
                )
            elif pos == (0, 0):
                ax.text(
                    c + 0.14, r + 0.18, "S", ha="left", va="top",
                    color="#0c5460", fontsize=9, fontweight="bold"
                )
            elif pos in env.start_positions:
                ax.text(
                    c + 0.14, r + 0.18, "S*", ha="left", va="top",
                    color="#856404", fontsize=8, fontweight="bold"
                )


def plot_policy_arrows(q_table_dir, epsilons, save_path, seed=0):
    """为各 ε 绘制最终策略箭头图（标注障碍、起点与目标）。"""
    env = GridWorld(seed=100)
    # 动作 0:上, 1:下, 2:左, 3:右 -> 对应的 (dx, dy)（y 轴向下）
    action_vectors = {
        0: (0.0, -0.32),
        1: (0.0, 0.32),
        2: (-0.32, 0.0),
        3: (0.32, 0.0),
    }

    fig, axes = plt.subplots(1, len(epsilons), figsize=(5.2 * len(epsilons), 5.2), dpi=200)
    if len(epsilons) == 1:
        axes = [axes]

    for ax, eps in zip(axes, epsilons):
        q_path = os.path.join(q_table_dir, f"Q_eps{eps:g}_seed{seed}.npy")
        q_table = np.load(q_path)

        draw_grid_base(ax, env)

        for r in range(env.size):
            for c in range(env.size):
                pos = (r, c)
                if pos in env.obstacles or pos == env.goal:
                    continue
                state = env.encode(pos)
                action = int(np.argmax(q_table[state]))
                dx, dy = action_vectors[action]
                ax.annotate(
                    "",
                    xy=(c + 0.5 + dx, r + 0.5 + dy),
                    xytext=(c + 0.5 - dx * 0.45, r + 0.5 - dy * 0.45),
                    arrowprops=dict(
                        arrowstyle="->,head_width=0.25,head_length=0.28",
                        color="#0d6efd",
                        lw=2.0,
                    ),
                )

        ax.set_title(f"最终策略箭头图（ε = {eps:g}, seed = {seed}）", fontsize=11, fontweight="bold")

    fig.suptitle("不同 ε 下的最终贪心策略（S: 展示起点 (0,0)，S*: 其他训练起点，G: 目标）", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def plot_paths_from_origin(q_table_dir, epsilons, save_path, seed=0):
    """为各 ε 绘制从 (0, 0) 出发的贪心移动路径图，循环或超 100 步标注为失败。"""
    env = GridWorld(seed=100)

    fig, axes = plt.subplots(1, len(epsilons), figsize=(5.2 * len(epsilons), 5.2), dpi=200)
    if len(epsilons) == 1:
        axes = [axes]

    for ax, eps in zip(axes, epsilons):
        q_path = os.path.join(q_table_dir, f"Q_eps{eps:g}_seed{seed}.npy")
        q_table = np.load(q_path)

        res = evaluate_single_start(env, q_table, start=(0, 0), max_steps=100)
        path = res["path"]

        draw_grid_base(ax, env)

        xs = [c + 0.5 for (_, c) in path]
        ys = [r + 0.5 for (r, _) in path]
        line_color = "#d63384" if res["success"] else "#dc3545"

        # 绘制带箭头的路径连线
        for i in range(len(path) - 1):
            is_to_goal = path[i + 1] == env.goal
            ax.annotate(
                "",
                xy=(xs[i + 1], ys[i + 1]),
                xytext=(xs[i], ys[i]),
                arrowprops=dict(
                    arrowstyle="->,head_width=0.22,head_length=0.25",
                    color=line_color,
                    lw=2.4,
                    shrinkA=6,
                    shrinkB=20 if is_to_goal else 6,
                ),
            )

        # 标注途经步号（起点为 0）
        visited_label_count = {}
        for idx, (r, c) in enumerate(path):
            if (r, c) == env.goal:
                continue
            offset = visited_label_count.get((r, c), 0) * 0.16
            visited_label_count[(r, c)] = visited_label_count.get((r, c), 0) + 1
            ax.text(
                c + 0.78,
                r + 0.22 + offset,
                str(idx),
                ha="center",
                va="center",
                fontsize=8.5,
                color="#212529",
                bbox=dict(boxstyle="circle,pad=0.15", facecolor="white", edgecolor=line_color, lw=0.9),
            )

        status_text = (
            f"成功 | 步数: {res['length']} | 回报: {res['return']:.2f}"
            if res["success"]
            else f"失败({res['fail_reason']}) | 步数: {res['length']} | 回报: {res['return']:.2f}"
        )
        ax.set_title(
            f"ε = {eps:g} (seed={seed}) 从 (0,0) 出发路径\n{status_text}",
            fontsize=10.5,
            fontweight="bold",
        )

    fig.suptitle("不同 ε 下从起点 (0, 0) 到目标 (4, 4) 的最终贪心路径", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=200)
    plt.close(fig)


def generate_all_figures(result_dir=None, epsilons=(0.0, 0.1, 0.3), seed_for_map=0):
    """生成作业所需的全部图表。"""
    if result_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        result_dir = os.path.join(base_dir, "results")

    fig_dir = os.path.join(result_dir, "figures")
    q_table_dir = os.path.join(result_dir, "q_tables")
    os.makedirs(fig_dir, exist_ok=True)

    # 1. 完整 30,000 步学习曲线（作业主图）
    raw_csv = os.path.join(result_dir, "evaluation_records.csv")
    records = load_records(raw_csv)
    main_curve_path = os.path.join(fig_dir, "learning_curves_30000.png")
    plot_learning_curves(
        records,
        epsilons=epsilons,
        save_path=main_curve_path,
        title_prefix="5×5 网格 Q-Learning 学习曲线（1,000–30,000 步）",
    )
    print("已生成：", main_curve_path)

    # 2. 前 1,000 步细粒度收敛放大图（便于分析不同 ε 的前期学习速度）
    early_csv = os.path.join(result_dir, "early_evaluation_records.csv")
    if os.path.exists(early_csv):
        early_records = load_records(early_csv)
        early_curve_path = os.path.join(fig_dir, "learning_curves_early_1000.png")
        plot_learning_curves(
            early_records,
            epsilons=epsilons,
            save_path=early_curve_path,
            title_prefix="5×5 网格前期收敛过程放大图（0–1,000 步）",
        )
        print("已生成：", early_curve_path)

    # 3. 最终策略箭头图
    policy_path = os.path.join(fig_dir, "final_policy_arrows.png")
    plot_policy_arrows(q_table_dir, epsilons=epsilons, save_path=policy_path, seed=seed_for_map)
    print("已生成：", policy_path)

    # 4. 从 (0, 0) 出发的路径图
    origin_path = os.path.join(fig_dir, "path_from_0_0.png")
    plot_paths_from_origin(q_table_dir, epsilons=epsilons, save_path=origin_path, seed=seed_for_map)
    print("已生成：", origin_path)


if __name__ == "__main__":
    generate_all_figures()
