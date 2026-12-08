
from train import train_agent
from evaluate import evaluate_agent, print_evaluation


# 1. 先训练智能体
agent = train_agent(
    epsilon=0.1,
    total_steps=30000,
    seed=0
)


# 2. 对训练结果进行评估
results, success_rate, average_return, average_length = (
    evaluate_agent(agent)
)


# 3. 输出评估结果
print_evaluation(
    results,
    success_rate,
    average_return,
    average_length
)
