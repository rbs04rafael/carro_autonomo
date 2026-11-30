
from wrappers import TradutorDeAcao, TradutorDeObservacao, LimitadorParado
import racecar_gym.envs.gym_api 
import gymnasium as gym

TOTAL_TIMESTEPS = int(1e6)
TEAM_ENTITY = "rbs04rafael-barbosa-ufrrj"
PROJECT = "projeto-racecar"

def criar_ambiente():
    env = gym.make(
        id='SingleAgentAustria-v0',
        render_mode='rgb_array_follow'
    )
    
    #envolvendo os ambientes
    env = LimitadorParado(env)
    env = TradutorDeAcao(env)
    env = TradutorDeObservacao(env)

    return env

if __name__ == "__main__":
    from stable_baselines3 import PPO
    from callbacks import CustomCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.env_util import make_vec_env
    import wandb
        
    total_ambientes = 2
    
    run = wandb.init(
        entity=TEAM_ENTITY,
        project=PROJECT,
        name = "lidar_108_coli_m20_s_time_act_mod_s_fram_rew_rollout2048_vel_max_LimiteParado",
        sync_tensorboard=True,
        config={
            "policy_type": "MultiInputPolicy",
            "total_timesteps": TOTAL_TIMESTEPS,
            "env_id": "SingleAgentAustria-v0",
        },
        settings=wandb.Settings(console="off")
    )
    
    vec_env = make_vec_env(criar_ambiente, n_envs=total_ambientes, seed=42, vec_env_cls=SubprocVecEnv)

    #treinando o modelo
    policy_kwargs = dict(net_arch=[128,128])
     
    model = PPO("MultiInputPolicy", env=vec_env, policy_kwargs=policy_kwargs, verbose=1, tensorboard_log =f"./logs_tensorboard/{run.id}")
    callback = CustomCallback()
    model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=True, callback=callback)
    model.save("ppo_racecar_multiinput")

    run.finish()
    vec_env.close()
    