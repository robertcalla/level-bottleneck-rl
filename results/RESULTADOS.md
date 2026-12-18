# Resultados do experimento piloto

Configuracao: 50000 passos por execucao, 4 seed(s), beta do ICM = 0.01.

## Exp. A: deteccao estrutural so com w(v) (betweenness), limiar z >= 2

| Mapa | Precisao | Recall | F1 | P@k | celulas marcadas / anotadas |
|---|---|---|---|---|---|
| duas_salas | 0.33 | 1.00 | 0.50 | 0.00 | 3 / 1 |
| tres_salas | 0.33 | 1.00 | 0.50 | 0.00 | 6 / 2 |
| quatro_salas | 0.33 | 0.75 | 0.46 | 0.25 | 9 / 4 |

## Exp. B: agentes (avaliacao com politica estocastica)

Deteccao = celulas com s(v) = w(v)·rho(v) no z >= 2, onde rho(v) e a fracao de episodios que passam por v.

| Mapa | Agente | Sucesso | Passos/ep. | H norm. (aval.) | Cobertura (aval.) | H norm. (treino) | Cobertura (treino) | Det. P | Det. R | Det. F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| duas_salas | Aleatorio | 0.04 | 197.41 | 0.88 | 1.00 | - | - | 0.25 | 1.00 | 0.40 |
| duas_salas | A* | 1.00 | 20.00 | 0.65 | 0.19 | - | - | 0.25 | 1.00 | 0.40 |
| duas_salas | PPO (beta=0) | 1.00 ± 0.00 | 20.10 ± 0.05 | 0.76 ± 0.01 | 0.47 ± 0.01 | 0.88 ± 0.01 | 0.94 ± 0.04 | 0.27 ± 0.04 | 1.00 ± 0.00 | 0.43 ± 0.04 |
| duas_salas | PPO+ICM (beta=0.01) | 0.44 ± 0.39 | 142.85 ± 66.61 | 0.74 ± 0.14 | 0.76 ± 0.16 | 0.86 ± 0.04 | 1.00 ± 0.00 | 0.23 ± 0.14 | 0.75 ± 0.43 | 0.35 ± 0.21 |
| tres_salas | Aleatorio | 0.01 | 249.77 | 0.87 | 1.00 | - | - | 0.25 | 0.50 | 0.33 |
| tres_salas | A* | 1.00 | 26.00 | 0.71 | 0.25 | - | - | 0.29 | 1.00 | 0.44 |
| tres_salas | PPO (beta=0) | 0.25 ± 0.43 | 197.07 ± 91.67 | 0.64 ± 0.14 | 0.56 ± 0.18 | 0.79 ± 0.08 | 0.92 ± 0.07 | 0.13 ± 0.14 | 0.38 ± 0.41 | 0.20 ± 0.21 |
| tres_salas | PPO+ICM (beta=0.01) | 0.08 ± 0.08 | 243.64 ± 6.50 | 0.79 ± 0.09 | 0.76 ± 0.27 | 0.84 ± 0.02 | 1.00 ± 0.00 | 0.17 ± 0.10 | 0.38 ± 0.22 | 0.24 ± 0.14 |
| quatro_salas | Aleatorio | 0.07 | 245.72 | 0.90 | 1.00 | - | - | 0.33 | 0.50 | 0.40 |
| quatro_salas | A* | 1.00 | 20.00 | 0.66 | 0.20 | - | - | 0.29 | 0.50 | 0.36 |
| quatro_salas | PPO (beta=0) | 1.00 ± 0.00 | 20.29 ± 0.16 | 0.73 ± 0.04 | 0.40 ± 0.11 | 0.92 ± 0.01 | 1.00 ± 0.00 | 0.31 ± 0.02 | 0.50 ± 0.00 | 0.38 ± 0.02 |
| quatro_salas | PPO+ICM (beta=0.01) | 0.75 ± 0.43 | 88.56 ± 93.34 | 0.72 ± 0.05 | 0.64 ± 0.09 | 0.90 ± 0.06 | 1.00 ± 0.00 | 0.29 ± 0.05 | 0.44 ± 0.11 | 0.35 ± 0.07 |

## Exp. C: correcao gulosa (acao remove_blockage)

| Mapa | Parede removida | max w antes → depois | w medio em B* antes → depois | Caminho S→E antes → depois |
|---|---|---|---|---|
| duas_salas | (7, 6) | 0.522 → 0.319 | 0.505 → 0.304 | 20 → 20 |
| tres_salas | (6, 12) | 0.464 → 0.460 | 0.447 → 0.344 | 26 → 22 |
| quatro_salas | (5, 4) | 0.287 → 0.265 | 0.246 → 0.201 | 20 → 20 |

Figuras: `fig1_centralidade.png`, `fig2_curvas_aprendizado.png`, `fig3_visitacao.png`, `fig4_correcao.png`.
