import numpy as np
class QLearningAgent:
    """
    Q-Learning智能体
    """
    def __init__(
        self,
        state_size=25,
        action_size=4,
        alpha=0.1,
        gamma=0.95,
        epsilon=0.1,
        seed=None
    ):
        self.state_size=state_size
        self.action_size=action_size
        self.alpha=alpha
        self.gamma=gamma
        self.epsilon=epsilon
        self.rng=np.random.default_rng(seed)
        self.Q=np.zeros(
            (state_size,action_size),
            dtype=float
        )

    def choose_action(self,state):
        random_value=self.rng.random()
        if random_value<self.epsilon:
            action=self.rng.integers(
                self.action_size
            )           
        else:
            q_values=self.Q[state]
            max_q=np.max(q_values)
            best_action=np.flatnonzero(
                q_values==max_q
            )
            action=self.rng.choice(best_action)
        return int(action)

    def update_Q(self,state,action,reward,next_state,terminated):
        if terminated:
            target=reward
        else:
            max_next_q=np.max(
                self.Q[next_state]
            )
            target=(reward+self.gamma*max_next_q)
        td_error=target-self.Q[state,action]
        self.Q[state,action]+=(self.alpha*td_error)
        return td_error
