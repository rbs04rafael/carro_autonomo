from stable_baselines3.common.callbacks import BaseCallback
import yaml
import numpy as np

class CustomCallback(BaseCallback):
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        
        caminho_cenario = 'scenarios/austria.yml'

        with open(caminho_cenario, 'r') as arquivo:
            cenario = yaml.safe_load(arquivo)
            
        self.time_limit : float = cenario['agents'][0]['task']['params']['time_limit']
        
        self.termino_colisao : int = 0
        self.termino_tempo : int = 0
        self.termino_parado : int = 0
        self.termino_sucesso : int = 0
        self.termino_parado : int = 0
        
    def _on_training_start(self) -> None:
        self.volta_anterior = np.ones(self.training_env.num_envs,dtype=np.int32)
        self.tempo_inicio_volta = np.zeros(self.training_env.num_envs,dtype=np.float32)
        self.posicao_inicial = [None] * self.training_env.num_envs
        
    def _on_step(self) -> bool:
        for i in range(self.training_env.num_envs):
            info = self.locals["infos"][i]
            #print(self.locals["infos"][0].keys())

            #Se o episódio iniciou agora, salva o progresso inicial
            if self.posicao_inicial[i] is None:
                self.posicao_inicial[i] = info.get("progress") + info.get("lap")
        
            #acompanhamento do tempo médio de cada volta
            if info.get("lap") > self.volta_anterior[i]:
                tempo_volta  = info.get("time") - self.tempo_inicio_volta[i]
            
                self.logger.record_mean("progresso/tempo_da_volta", tempo_volta)
            
                #essas variáveis são zeradas quando o ep acaba
                self.volta_anterior[i] = info.get("lap")
                self.tempo_inicio_volta[i] = info.get("time")
            
            #acompanhamento da contramão
            self.logger.record_mean("progresso/taxa_contra_mao", info.get("wrong_way"))

            if self.locals["dones"][i]:
                #acompanhamento do progresso por episódio e por rollout usando média
                progresso = info.get("progress") + info.get("lap") - self.posicao_inicial[i]
                self.posicao_inicial[i] = None

                if progresso is not None:
                    self.logger.record_mean("progresso/progresso_medio_ep", progresso)
                
                colisao = info.get("wall_collision")
                tempo = info.get("time")
            
                #acompanhamento do motivo de termino por rollout
                if colisao:
                    self.termino_colisao += 1
                elif tempo > self.time_limit:
                    self.termino_tempo += 1
                elif info.get("parado"):
                    self.termino_parado += 1
                else:
                    self.termino_sucesso += 1
            
                #continuação do acompanhamento do tempo de cada volta
                self.volta_anterior[i] = 1
                self.tempo_inicio_volta[i] = 0.0
            
                recompensa_total_ep = info["episode"]["r"]
            
                self.logger.record_mean("recompensa/recompensa_por_segundo", (recompensa_total_ep / tempo))
        
            #acompanhamento da recompensa média por rollout usando média
            recompensa = self.locals["rewards"][i]
            if recompensa is not None:
                self.logger.record_mean("recompensa/recompensa_media_rollout", recompensa)
        
        return True

    def _on_rollout_end(self) -> None:
        self.logger.record("termino/termino_por_colisao", self.termino_colisao)
        self.logger.record("termino/termino_por_tempo", self.termino_tempo)
        self.logger.record("termino/termino_por_sucesso", self.termino_sucesso)
        self.logger.record("termino/termino_por_parado", self.termino_parado)
        
        total_de_eps = self.termino_tempo + self.termino_colisao + self.termino_sucesso + self.termino_parado
       
        if total_de_eps > 0: 
            self.logger.record("termino/%_de_colisao", (self.termino_colisao / total_de_eps) )
            self.logger.record("termino/%_de_tempo_limite", (self.termino_tempo / total_de_eps))
            self.logger.record("termino/%_de_sucesso", (self.termino_sucesso / total_de_eps))
            self.logger.record("termino/%_de_parado", (self.termino_parado / total_de_eps))
        
        self.termino_colisao = 0
        self.termino_tempo = 0
        self.termino_sucesso = 0
        self.termino_parado = 0