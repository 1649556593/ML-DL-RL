from Environment import GridWorld

# 创建一个网格世界环境
env = GridWorld(seed=0)
# ==========================================
# 测试1：普通移动
# ==========================================

print("========== 测试1：普通移动 ==========")

# 将机器人放置在 (0,0)
state = env.reset(start=(0, 0))

# 执行动作3：向右移动
next_state, reward, terminated, truncated = env.step(3)

print("当前状态：", env.decode(state))
print("下一状态：", env.decode(next_state))
print("获得奖励：", reward)
print("真正终止：", terminated)
print("是否截断：", truncated)


# ==========================================
# 测试2：碰撞障碍物
# ==========================================

print("\n========== 测试2：碰撞障碍 ==========")

# 将机器人放置在障碍物左侧
env.reset(start=(0, 1))

# 向右移动，尝试进入 (0,2)
# 但是 (0,2) 是障碍物
next_state, reward, terminated, truncated = env.step(3)

print("机器人当前位置：", env.decode(next_state))
print("获得奖励：", reward)

# ==========================================
# 测试3：越界
# ==========================================

print("\n========== 测试3：越界 ==========")

# 将机器人放置在左上角 (0,0)
env.reset(start=(0, 0))

# 执行动作0：向上移动
# 由于已经位于第一行，因此会越界
next_state, reward, terminated, truncated = env.step(0)

print("机器人当前位置：", env.decode(next_state))
print("获得奖励：", reward)


# ==========================================
# 测试4：到达目标
# ==========================================

print("\n========== 测试4：到达目标 ==========")

# 将机器人放置在 (4,2)
env.reset(start=(4, 2))

# 第一步向右，从 (4,2) 移动到 (4,3)
env.step(3)

# 第二步向右，从 (4,3) 移动到 (4,4)
next_state, reward, terminated, truncated = env.step(3)

print("机器人当前位置：", env.decode(next_state))
print("获得奖励：", reward)
print("真正终止：", terminated)
print("是否截断：", truncated)


# ==========================================
# 测试5：达到100步上限
# ==========================================

print("\n========== 测试5：100步截断 ==========")

# 将机器人放置在 (0,0)
env.reset(start=(0, 0))

# 连续执行100次向上移动
# 每次都会因为越界而留在原地
for i in range(100):
    next_state, reward, terminated, truncated = env.step(0)

print("机器人当前位置：", env.decode(next_state))
print("实际执行步数：", env.steps)
print("真正终止：", terminated)
print("是否截断：", truncated)


# ==========================================
# 测试6：验证坐标与状态编号转换
# ==========================================

print("\n========== 测试6：状态编码 ==========")

# 测试二维坐标转换为状态编号
position = (2, 3)
state = env.encode(position)

# 测试状态编号还原为二维坐标
decoded_position = env.decode(state)

print("原始坐标：", position)
print("转换后的状态编号：", state)
print("还原后的坐标：", decoded_position)

print("\n========== 所有环境测试执行完毕 ==========")
