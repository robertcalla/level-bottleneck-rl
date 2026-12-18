# Experimento piloto: gargalos de level design com PPO + ICM

Primeira validação empírica do artigo *Identifying and Correcting Level Design
Bottlenecks via Deep Reinforcement Learning*. O ambiente reproduz, em Python, a
matriz 2D que o módulo de extração do Godot gera (Sec. 4.2): 0 = livre, 1 = parede.
Assim dá para treinar e calibrar sem o overhead de comunicação com o Godot.

## Requisitos

`numpy`, `torch`, `networkx`, `matplotlib` (sem Gym nem Stable-Baselines3: o PPO e o ICM estão implementados à mão).

## Como rodar

```
pip install -r requirements.txt
python run_experiments.py --steps 50000 --seeds 4 --beta 0.01
```

A saída vai para `results/`: `RESULTADOS.md` (tabelas), `results.json` (dados brutos) e 4 figuras.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `maps.py` | 3 mapas em ASCII (2, 3 e 4 salas). `B` = gargalo anotado à mão (conjunto B* da Sec. 6.1). |
| `grid_env.py` | Ambiente vetorizado: observação de 3 canais (paredes, agente, saída), 5 ações de navegação, +1 ao chegar na saída. |
| `graph_metrics.py` | Grafo de navegação, centralidade w(v), A*, precisão/recall/F1 (Eq. 6-8) e entropia de visitação (Eq. 9). |
| `ppo_icm.py` | CNN da Tabela 2, ator-crítico, ICM (Eq. 4-5) e PPO com os hiperparâmetros da Tabela 4. |
| `run_experiments.py` | Roda os experimentos A, B e C e gera figuras e tabelas. |
