# Plano de Alterações — Treinamento PPO para Completar 100% da Pista (Austria)

Este documento reúne o diagnóstico dos treinos anteriores e o plano de alterações para levar o agente a completar **100% da pista `SingleAgentAustria-v0`**, mantendo **100% da velocidade máxima do carro livre** (sem limitar o acelerador).

---

## 1. Diagnóstico dos Resultados Anteriores

Referência de melhor run até o momento: `wandb/run-20261121_180615-5qs7r5cn` (**62,9%** de progresso médio, `rollout/ep_rew_mean = 28.39`, `train/std = 0.82`, 100% dos episódios encerrados por colisão).

### Por que a configuração atual travou e decaiu em ~36%
1. **Velocidade livre + horizonte efetivo curto na Curva 2 (~36% da pista):**
   - No `5qs7r5cn`, `act[0]` era limitado a `[-0.5, 0.2]` (25%–60% da velocidade máxima).
   - Com a velocidade 100% livre (`act[0] ∈ [-1, 1]`), o carro chega em velocidade máxima ao final da reta longa antes da **Curva 2** (grampo de ~160° em `docs/tracks/austria.png`, localizado em ~36% da pista). Como o esterçamento máximo é `0.42 × 0.5 = 0.21 rad` (~12°), o carro precisa aprender a **frear antes da curva**.
   - Sem `ActionRepeat`, com `time_step = 0.01` (100 Hz) e `gamma = 0.99`, o horizonte efetivo do crítico é de apenas `1 / (1 - 0.99) = 100 steps = 1,0 s` — curto demais para associar "frear no fim da reta" com "evitar a colisão 3 segundos depois".
2. **`pose` global sem normalização:**
   - O sensor `pose` fornece coordenadas globais `[x, y, z, roll, pitch, yaw]` com `x, y` chegando a `±100`, sem `VecNormalize`.
   - Essas magnitudes dominam os gradientes da rede `[128, 128]` e fazem o agente depender da posição absoluta em vez da geometria local do LiDAR. Ao entrar em novas regiões da pista após 36%, a mudança brusca de `(x, y)` desestabiliza a política e causa **decaimento**.
   - Em `racecar_gym/bullet/util.py`, `velocity` já é rotacionada para o **referencial local do carro**, tornando `lidar + velocity` suficientes e mais estáveis.

### Por que até o `5qs7r5cn` travou em 62,9% (Curva 3/4)
3. **Descasamento de frequência (Simulação 100 Hz vs. LiDAR 25 Hz):**
   - A física roda a 100 Hz (`time_step = 0.01`), mas em `models/vehicles/racecar/racecar.yml` o LiDAR atualiza a **25 Hz** — em **3 de cada 4 steps**, o agente recebe uma leitura congelada do LiDAR enquanto aplica ruído de exploração (`std = 0.82`) no volante.
4. **Largada sempre em 0% (`mode='grid'`):**
   - Todo episódio começa no mesmo ponto da linha de largada, concentrando quase toda a experiência no trecho inicial (0%–60%) e raramente expondo o agente às Curvas 4, 5, 6, 7 e 8.
5. **Ausência de normalização, LR constante e falta de salvamento do melhor checkpoint:**
   - Observações sem normalização (`lidar` em `[0.25, 15]` vs `velocity` em `[-14, 14]`), `learning_rate` fixo em `3e-4` até o final do treino (facilitando queda pós-pico) e `model.save()` salvando apenas o último peso do treino.

---

## 2. Plano de Alterações (Arquivo por Arquivo)

### 2.1. `scenarios/austria.yml`
- **O que mudar:** remover `pose` da lista de sensores do agente `A`, mantendo `collision_reward: -20.0` e `frame_reward: -0.001`.
- **Por quê:** elimina o ruído/instabilidade de coordenadas globais e mantém o balanço de recompensas saudável (`+95` a `+98` por volta limpa; `-12` parado nos 120s; `-20` por colisão).

```yaml
agents:
  - id: A
    vehicle:
      name: racecar
      sensors: [ lidar, velocity ]
      actuators: [speed, steering]
    task:
      task_name: maximize_progress
      params: {laps: 1, time_limit: 120.0, terminate_on_collision: True, collision_reward: -20.0, frame_reward: -0.001}
```

---

### 2.2. `wrappers.py`
- **O que mudar:**
  1. Manter `TradutorDeAcao` **100% livre** (`act[0]` em `[-1.0, 1.0]`, sem nenhum limite artificial de velocidade).
  2. Em `TradutorDeObservacao`, remover `"pose"` do `self.observation_space` e do retorno de `observation()`, mantendo apenas `"lidar"` (`108` setores via `min`) e `"velocity"` (`6` dimensões locais).

```python
class TradutorDeObservacao(gym.ObservationWrapper):
    def __init__(self, env, n_setores: int = 108):
        super().__init__(env)
        self.n_setores = n_setores
        lidar_space = env.observation_space.spaces["lidar"]

        self.observation_space = spaces.Dict(
            {
                "lidar": spaces.Box(
                    low=lidar_space.low[:n_setores],
                    high=lidar_space.high[:n_setores],
                    shape=(n_setores,),
                    dtype=np.float32,
                ),
                "velocity": copy.deepcopy(env.observation_space.spaces["velocity"]),
            }
        )

    def observation(self, obs):
        lidar_reduzido = obs["lidar"].reshape(self.n_setores, -1).min(axis=1)

        return {
            "lidar": lidar_reduzido.astype(np.float32),
            "velocity": obs["velocity"],
        }
```

---

### 2.3. `treinar.py`
- **O que mudar:**
  1. **Adicionar `SingleAgentActionRepeat(env, steps=4)`** (de `racecar_gym.envs.gym_api.wrappers`):
     - Sincroniza a frequência de decisão com o LiDAR (**25 Hz**, leitura nova em todo step).
     - Aumenta o horizonte efetivo com `gamma = 0.99` de **1,0 s → 4,0 s**, permitindo aprender a frear com antecedência para os grampos de 160° mesmo com velocidade 100% livre.
     - Reduz a tremedeira de alta frequência no volante e faz cada step de treino avançar 4× mais pista (`500_000` steps de RL equivalem a **2.000.000** de steps de física).
  2. **Adicionar `FixedResetMode(env, mode='random')` no ambiente de treino:**
     - Espalha o ponto inicial ao longo de toda a pista (orientado no sentido correto), treinando todas as 8 curvas desde o início.
  3. **Adicionar `VecNormalize` (`norm_obs=True, norm_reward=True, clip_obs=10.0`):**
     - Normaliza `lidar` e `velocity` (média 0, variância 1) e estabiliza a função de valor do PPO.
     - Salvar as estatísticas ao final (`vec_env.save("vec_normalize.pkl")`) para reutilizar na execução.
  4. **Adicionar `EvalCallback` com ambiente separado em `mode='grid'`:**
     - Avalia periodicamente o desempenho real em **voltas completas a partir do grid (0% → 100%)** usando `deterministic=True`.
     - Salva automaticamente o melhor checkpoint em `./melhor_modelo/best_model.zip` (e sincroniza as estatísticas do `VecNormalize`), evitando perder o melhor agente caso ocorra oscilação no fim do treino.
  5. **Estabilizar hiperparâmetros do PPO contra decaimento:**
     - `learning_rate`: decaimento linear de `3e-4` até `1e-5` (em vez de `3e-4` fixo).
     - `target_kl=0.02`: interrompe épocas de atualização quando a política muda bruscamente demais, prevenindo colapso/decaimento de desempenho.
     - `gamma=0.99`, `n_steps=2048`, `policy_kwargs=dict(net_arch=[128, 128])` (ou `[256, 256]`).
     - `TOTAL_TIMESTEPS = 500_000` (equivalente a 2M de steps físicos com `ActionRepeat(4)`).

```python
from racecar_gym.envs.gym_api.wrappers import SingleAgentActionRepeat, FixedResetMode
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import CallbackList, EvalCallback

def criar_ambiente(reset_mode: str = "random"):
    env = gym.make(
        id="SingleAgentAustria-v0",
        render_mode="rgb_array_follow",
    )
    env = FixedResetMode(env, mode=reset_mode)
    env = SingleAgentActionRepeat(env, steps=4)
    env = TradutorDeAcao(env)
    env = TradutorDeObservacao(env)
    return env

def lr_linear(progresso_restante: float) -> float:
    return 1e-5 + progresso_restante * (3e-4 - 1e-5)
```

---

### 2.4. `callbacks.py`
- **O que mudar:**
  1. **Medir progresso percorrido no episódio (compatível com `mode='random'`):**
     - Como `info.get("progress")` é a posição absoluta na pista (`0..1`), no treino com `mode='random'` registrar `progresso_inicial` no primeiro step de cada episódio e calcular o **progresso percorrido** (`(lap - 1) + progress - progresso_inicial`), tratando o cruzamento da linha de chegada.
     - Assim `custom/progresso_medio_ep` continua representando o quanto o carro realmente avançou (e no `EvalCallback` em `mode='grid'` acompanha a volta completa de 0% a 100%).
  2. **Proteção contra divisão por zero:**
     - Na linha de `custom/recompensa_por_segundo`, verificar `if tempo and tempo > 0:` antes de calcular `recompensa_total_ep / tempo`.
  3. **Sincronização do `VecNormalize` ao salvar o melhor modelo (opcional/recomendado):**
     - Salvar `vec_normalize_best.pkl` junto do `best_model.zip` sempre que o `EvalCallback` encontrar um novo recorde.

---

### 2.5. `executar.py`
- **O que mudar:**
  1. Aplicar o **mesmo** `SingleAgentActionRepeat(env, steps=4)` usado no treino (para a política operar nos mesmos 25 Hz em que foi treinada).
  2. Envolver o ambiente em `DummyVecEnv` e carregar o `VecNormalize` salvo com `training=False` e `norm_reward=False`:

```python
from racecar_gym.envs.gym_api.wrappers import SingleAgentActionRepeat
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

def criar_env_execucao():
    env = gym.make("SingleAgentAustria-v0", render_mode="human")
    env = SingleAgentActionRepeat(env, steps=4)
    env = TradutorDeAcao(env)
    env = TradutorDeObservacao(env)
    return env

vec_env = DummyVecEnv([criar_env_execucao])
vec_env = VecNormalize.load("vec_normalize.pkl", vec_env)
vec_env.training = False
vec_env.norm_reward = False

model = PPO.load("melhor_modelo/best_model", env=vec_env)
```

---

## 3. Métricas para Acompanhar no WandB

Ao rodar o novo treino, observar especialmente:
- **`eval/mean_reward` (no ambiente `mode='grid'`):** indica a aproximação de `+95` a `+98` (volta completa limpa).
- **`custom/%_de_sucesso` e `custom/%_de_colisao`:** acompanhar a transição de colisão para sucesso conforme o agente domina as 8 curvas.
- **`train/approx_kl` e `train/std`:** com `target_kl=0.02` e `lr` decrescente, `approx_kl` deve se manter estável e `std` cair gradualmente sem colapso da política.
- **`custom/taxa_contra_mao`:** deve permanecer próxima de `0` (atenção ao bug conhecido da `MaximizeProgressTask` em `racecar_gym/tasks/progress_based.py`, onde `delta = abs(...)` pode premiar contramão caso o carro dê meia-volta).

---

## 4. Ordem Sugerida de Execução

1. Atualizar `scenarios/austria.yml` e `wrappers.py` (remover `pose`, manter velocidade livre).
2. Atualizar `callbacks.py` (progresso percorrido + proteção `tempo > 0`).
3. Atualizar `treinar.py` (`ActionRepeat(4)`, `FixedResetMode('random')`, `VecNormalize`, `EvalCallback` em `grid`, `lr_linear` e `target_kl=0.02`).
4. Atualizar `executar.py` (`ActionRepeat(4)` + `VecNormalize.load`).
5. Rodar `python treinar.py` no ambiente `racecar_env` e acompanhar `eval/mean_reward` e `custom/progresso_medio_ep` no WandB.
