from wrappers import TradutorDeAcao, TradutorDeObservacao, ModificadorDeRecompensa
from racecar_gym.envs.gym_api.wrappers.action_repeat import SingleAgentActionRepeat
from racecar_gym.envs.gym_api.wrappers.resets import FixedResetMode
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
    env = SingleAgentActionRepeat(env, steps=4)
    env = ModificadorDeRecompensa(env)
    env = FixedResetMode(env, mode=reset_mode)
    env = TradutorDeAcao(env)
    env = TradutorDeObservacao(env)

    return env

if __name__ == "__main__":
    from stable_baselines3 import PPO
    from callbacks import CustomCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize, DummyVecEnv
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.env_util import make_vec_env
    import wandb
        
    total_ambientes = 2
    
    run = wandb.init(
        entity=TEAM_ENTITY,
        project=PROJECT,
        name = "lidar108_coliM10_sTime_FramRewM0.001_rollout2048_SAAR_callbackmod_lidar_velocity_RewParadoM0.15_VecNormalize_tkl0.02_entCoef0.01_ModeRandom_Eval",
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
     
    model = PPO("MultiInputPolicy", env=vec_env, policy_kwargs=policy_kwargs,
                ent_coef=0.01, target_kl=0.02, verbose=1,
                tensorboard_log =f"./logs_tensorboard/{run.id}")
    callback = CustomCallback()
    eval_callback = EvalCallback(
        eval_env, best_model_save_path="./melhor_modelo/", eval_freq=10000,
        n_eval_episodes=3, deterministic=True, render=False,
    )
    model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=True, callback=[callback, eval_callback])
    model.save("ppo_racecar_multiinput")
    vec_env.save("vec_normalize.pkl")

    run.finish()
    vec_env.close()
    eval_env.close()
    