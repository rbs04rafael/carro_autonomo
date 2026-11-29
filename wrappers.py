import copy
import gymnasium as gym
import numpy as np
from gymnasium import spaces


#construção do ambiente modificado - wrapper

#necessário devido a forma como a rede do SB3 passa os parâmetros de ação e forma como o ambiente recebe esses dados
class TradutorDeAcao(gym.ActionWrapper): 
    def __init__(self, env):
        super().__init__(env)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
    
    def action(self, act):  
        acao_traduzida = {
            'speed': np.array([act[0]],dtype=np.float32),
            'steering': np.array([act[1]], dtype=np.float32)
        } 

        return acao_traduzida

#necessário devido ao pyTorch lidar apenas com vetores e o "time", no ambiente, é apenas um escalar
#também é usado para reduzir o tamanho do lidar, assim a rede não fica tão sobrecarregada, visto que 
#o lidar padrão tem 1080 feixes e a rede possui 64 neorônios
class TradutorDeObservacao(gym.ObservationWrapper):
    def __init__(self, env, n_setores : int = 108):
        super().__init__(env)
        self.n_setores = n_setores
        lidar_space = env.observation_space.spaces["lidar"]
        
        self.observation_space = spaces.Dict(
            {
            "lidar": spaces.Box(
                low=lidar_space.low[:n_setores],
                high=lidar_space.high[:n_setores],
                shape=(n_setores,),
                dtype=np.float32
            ),
            "velocity": copy.deepcopy(env.observation_space.spaces["velocity"]),
            }
            )

    def observation(self, obs):
        lidar_reduzido = obs["lidar"].reshape(self.n_setores, -1).min(axis=1)
        
        return {
            "lidar": lidar_reduzido.astype(np.float32),
            "velocity": obs["velocity"]
        }

class ModificadorDeRecompensa(gym.Wrapper):
    def __init__(self, env, rec_vel : float = -0.15, limite_steps_lentos : int = 50):
        super().__init__(env)
        self.rec_vel = rec_vel
        self.steps_lentos : int = 0
        self.limite_steps_lentos = limite_steps_lentos

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        if info["time"] > 1.0 and info["velocity"][0] < 0.5:
            reward += self.rec_vel
            self.steps_lentos += 1
        else:
            self.steps_lentos = 0

        if not terminated and self.steps_lentos >= self.limite_steps_lentos:
            reward -= 10
            terminated = True 
            info["parado"] = True

        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        self.steps_lentos = 0
        return self.env.reset(**kwargs)

