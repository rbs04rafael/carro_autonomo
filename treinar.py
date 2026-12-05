
from wrappers import TradutorDeAcao, TradutorDeObservacao, LimitadorParado
import racecar_gym.envs.gym_api 
import gymnasium as gym

TOTAL_TIMESTEPS = int(500000)
TEAM_ENTITY = "rbs04rafael-barbosa-ufrrj"
PROJECT = "projeto-racecar"

def criar_ambiente(reset_mode : str = "random"):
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
    from sb3_contrib import TRPO
    from callbacks import CustomCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize, DummyVecEnv
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.env_util import make_vec_env
    import wandb
        
    total_ambientes = 2
    
    run = wandb.init(
        entity=TEAM_ENTITY,
        project=PROJECT,
        name = "TRPO_Sensores_Lidar_Velocity_Pose",
        sync_tensorboard=True,
        config={
            "policy_type": "MultiInputPolicy",
            "total_timesteps": TOTAL_TIMESTEPS,
            "env_id": "SingleAgentAustria-v0",
        },
        settings=wandb.Settings(console="off")
    )
    
    vec_env = make_vec_env(criar_ambiente, n_envs=total_ambientes, seed=42, vec_env_cls=SubprocVecEnv,
                           env_kwargs=dict(reset_mode="random"))
    #normalização
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_env = make_vec_env(
        criar_ambiente, n_envs=1, seed=123, vec_env_cls=DummyVecEnv,
        env_kwargs=dict(reset_mode="grid")
    )
    eval_env = VecNormalize(eval_env, training=False, norm_reward=False)

    #treinando o modelo
    policy_kwargs = dict(net_arch=[128,128])
     
    model = TRPO("MultiInputPolicy", env=vec_env, policy_kwargs=policy_kwargs, verbose=1, tensorboard_log =f"./logs_tensorboard/{run.id}")
    callback = CustomCallback()
    model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=True, callback=callback)
    model.save("trpo_racecar_multiinput")

    run.finish()
    vec_env.close()
    eval_env.close()
    