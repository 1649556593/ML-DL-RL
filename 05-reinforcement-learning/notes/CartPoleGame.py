import gymnasium as gym
import pygame  
#render_mode='human'新版 API 写法：渲染模式必须在创建环境时就固定，'human' 表示弹出一个图形窗口，按环境设定的帧率实时播放画面
env = gym.make('CartPole-v1', render_mode='human')
#重置环境获得初始化环境
state, info = env.reset()
for t in range(100):
    #每一步刷新窗口
    if env.render_mode is not None:
        env.render()
    print(state)
    #随机选择动作
    action = env.action_space.sample()
    #执行动作获得反馈
    """
    state：执行动作后的新状态；
    reward：即时奖励，CartPole 里每存活一步奖励 +1；
    terminated：任务自然终止，即杆子倒了（角度超过 ±12°）或小车跑出轨道（|位置| > 2.4）；
    truncated：外部截断，即达到最大步数限制（CartPole-v1 默认 500 步）；
    info：附加调试信息
    """
    state, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        print('Finished')
        break
env.close()