import numpy as np
#网格世界环境
class GridWorld:
    def __init__(self,seed=None):
        #地图尺寸
        self.size=5
        
        #障碍物坐标
        self.obstacles={
            (0,2),
            (1,2),
            (2,2),
            (3,0),
            (3,2),
        }
        #起点坐标
        self.start_positions=[
            (0,0),
            (0,4),
            (2,0),
            (4,0),
            (4,2),
        ]
        self.goal=(4,4)

        #动作：上下左右
        self.actions={
            0:(-1,0),
            1:(1,0),
            2:(0,-1),
            3:(0,1)
        }
        #设置随机种子
        self.rng=np.random.default_rng(seed)

        self.max_steps=100
        self.reset()

    #编码 二维坐标->一维状态编号
    def encode(self,position):
        row,col=position
        return row*self.size+col
    #解码 一维状态编号->二维坐标
    def decode(self,state):
        return divmod(state,self.size)

    #重置环境
    def reset(self,start=None):
        if start is None:
            index=self.rng.integers(len(self.start_positions))
            self.position=self.start_positions[index]
        else:
            row,col=start
            if not(0<=row<self.size and 0<=col<self.size):
                raise ValueError('指定的起点超出地图范围')
            if start in self.obstacles:
                raise ValueError('此处有障碍物不可做为起点')
            self.position=start
        self.steps=0
        return self.encode(self.position)

    #执行动作
    def step(self,action):
        if action not in self.actions:
            raise ValueError('无效动作')
        self.steps+=1

        #获取当前机器人位置
        row,col=self.position
        #获得本次动作对应的坐标变化量
        dr,dc=self.actions[action]
        #计算机器人尝试到达的新位置
        next_position=(row+dr,col+dc)
        terminated=False    #找到目标终止
        truncated=False     #未找到目标，步数超出限制而停止

        #判断是否发生碰撞
        #碰撞或越界
        if(
            not(
                0<=next_position[0]<self.size
                and 0<=next_position[1]<self.size
            )
            or next_position in self.obstacles
        ):
            reward=-0.1
            next_position=self.position
        #到终点
        elif next_position==self.goal:
            reward=1.0
            terminated=True
        #未碰撞且没到终点
        else:
            reward=-0.01
        #更新位置
        self.position=next_position

        if not terminated and self.steps>=self.max_steps:
            truncated=True

        next_state=self.encode(self.position)
        return next_state,reward,terminated,truncated