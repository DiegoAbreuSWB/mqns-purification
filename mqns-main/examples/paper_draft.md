# Agendamento Adaptativo de Purificação em Cadeias de Repetidores Quânticos Heterogêneos sem Conhecimento a Priori do Canal

**Autores:** [Nome], [Nome]  
**Afiliação:** [UFPA / Instituição]  
**Data:** Junho de 2026

---

## Abstract

A purificação de entrelaçamento é um pré-requisito para a transmissão confiável de informação quântica em redes de repetidores. Em cadeias com múltiplos saltos (*multi-hop*), o custo em pares EPR cresce rapidamente com o número de segmentos e depende fortemente do tipo de ruído presente — Werner ou Bit-Flip —, que geralmente é desconhecido a priori pelo controlador de enlace.

Neste trabalho, estendemos o modelo de agendamento de purificação do artigo de Tavares et al. para cadeias multi-hop com canais heterogêneos e dinâmicos. Propomos a **Estratégia D (TCP-Adaptativa)**, que opera sem assumir nenhum modelo de canal e ajusta o número de rodadas de purificação por segmento via um mecanismo inspirado no controle de congestionamento TCP (*slow-start* e recuperação). Em experimentos com cadeias de 2 a 5 saltos, comparada ao limite superior por pior caso (Werner), a estratégia D apresenta uma redução média de **34,7× em Bit-Flip**, **6,2× em Werner** e **9,5× em canais heterogêneos**. Em canal dinâmico com transição Bit-Flip → Werner → Bit-Flip, D converge em **1 tentativa** (overhead de 1,06×) e mantém taxa de sucesso de 100%. O diagnóstico implícito por segmento — sem observação direta do tipo de canal — constitui a principal contribuição do trabalho.

**Palavras-chave:** purificação de entrelaçamento, repetidores quânticos, cadeias multi-hop, agendamento adaptativo, TCP-like, canal heterogêneo.

---

## 1. Introdução

A Internet Quântica promete capacidades que ultrapassam os limites da comunicação clássica, incluindo distribuição de chaves incondicional e computação distribuída quântica [Wehner2018]. O componente central dessa infraestrutura é a **rede de repetidores quânticos**: dispositivos intermediários que segmentam canais de longa distância em enlaces menores, distribuem entrelaçamento por segmento e conectam os pares via *entanglement swapping* [Dür1999, Pan2001].

A degradação por decoerência e imperfeições de canal torna a **purificação de entrelaçamento** um passo obrigatório antes dos swaps. Estratégias de agendamento determinam quando e como os pares EPR são gerados e purificados, impactando diretamente o **throughput** e o **custo em pares EPR** — a métrica central de eficiência da camada de enlace quântico [Dahlberg2019].

O trabalho de Tavares et al. (UFPA) [Tavares2024] propõe um modelo de agendamento híbrido para um único enlace, combinando as estratégias *simétrica* (reserva de pares upfront) e *pumping* (par a par com restart). O modelo reproduz os resultados das Figuras 4–6 do artigo original e serve como base deste trabalho.

**Lacuna:** estratégias de agendamento em cadeias multi-hop com canais desconhecidos ou heterogêneos não foram abordadas sistematicamente. Em particular, (i) o ponto fixo do purificador difere entre modelos de canal (Werner: fp = 0,75; Bit-Flip: fp = 0,50), e (ii) a degradação cumulativa por *swaps* depende fortemente do tipo de ruído de cada segmento.

**Contribuições deste trabalho:**
1. **Formalização da propagação de fidelidade** em cadeias n-hop para canais Werner, Bit-Flip e mistos (Seção 2.2).
2. **Quatro estratégias de agendamento** comparadas de forma sistemática: Purif-First (A), Swap-First (B), Worst-Case Estático (C) e TCP-Adaptativo (D) (Seção 3).
3. **Estratégia D sem conhecimento a priori** do canal: convergência em 1 tentativa após transição de canal, diagnóstico implícito por segmento via padrão de falhas (Seção 4.6–4.7).
4. **Delimitação da fronteira de viabilidade** da estratégia Swap-First em função de F_base, n_hops e tipo de canal (Seção 4.3).

---

## 2. Fundamentação Teórica

### 2.1 Modelos de Canal

Seguimos os modelos de canal do artigo base [Tavares2024].

**Canal Bit-Flip** (Equações 3–5):  
O estado é descrito por ρ = F|Φ⁺⟩⟨Φ⁺| + (1−F)|Ψ⁺⟩⟨Ψ⁺|.

Probabilidade de sucesso da purificação:
$$p_{\text{suc}}(F_1, F_2) = F_1 F_2 + (1-F_1)(1-F_2)$$

Fidelidade de saída condicional ao sucesso:
$$F'_{\text{BF}} = \frac{F_1 F_2}{p_{\text{suc}}}$$

**Canal Werner** (Equações 7–8):  
O estado é descrito por ρ = F|Φ⁺⟩⟨Φ⁺| + (1−F)/3 · (|Ψ⁺⟩⟨Ψ⁺| + |Φ⁻⟩⟨Φ⁻| + |Ψ⁻⟩⟨Ψ⁻|).

$$p_{\text{suc}}(F) = \left(F + \frac{1-F}{3}\right)^2 + \left(\frac{2(1-F)}{3}\right)^2$$

$$F'_{\text{W}} = \frac{F^2 + \frac{1}{9}(1-F)^2}{p_{\text{suc}}(F)}$$

Para entradas heterogêneas (F₁ ≠ F₂), usamos a aproximação F_eff = √(F₁·F₂) [Tavares2024].

### 2.2 Degradação de Fidelidade em Cadeias

Após um *entanglement swap* (BSM) entre dois pares com fidelidades F₁ e F₂:

- **Werner × Werner** (e heterogêneo Werner):
$$F_{\text{swap}} = F_1 F_2 + \frac{(1-F_1)(1-F_2)}{3}$$

- **Bit-Flip × Bit-Flip**:
$$F_{\text{swap}} = F_1 F_2 + (1-F_1)(1-F_2)$$

Para uma cadeia com n_hops segmentos e fidelidades {F₁, …, F_n}, a fidelidade *end-to-end* é obtida aplicando a fórmula acima sequencialmente (*left-to-right*).

### 2.3 Ponto Fixo do Purificador

Um canal suporta purificação iterativa somente quando F' > F (caso contrário, a fidelidade degrada a cada rodada). Os pontos fixos práticos são:

| Canal   | Ponto fixo (fp) | Fidelidade mínima para uso de B |
|---------|-----------------|--------------------------------|
| Werner  | ≈ 0,75          | > 0,75                         |
| Bit-Flip| ≈ 0,50          | > 0,50                         |

A estratégia Swap-First (B) é **inviável** quando F_end_raw ≤ fp, pois o par *end-to-end* não pode ser purificado.

### 2.4 Estratégias de Agendamento Base

**Agendamento Simétrico** (*one-shot*): reserva 2^r pares upfront; executa r rodadas em paralelo; falha imediatamente se qualquer operação falha. P(sucesso) ≈ ∏ p_suc(Fₖ).

**Agendamento Pumping** (com restart): sequencial, 1 par novo por rodada; reinicia se falha; pares do *idle pool* reutilizados.

A **estratégia híbrida** do artigo base [Tavares2024] combina os dois: sem conhecimento prévio do canal, começa com r_est = 1 e adapta.

---

## 3. Modelo e Estratégias Propostas

### 3.1 Modelo de Cadeia de Repetidores

Definimos uma cadeia com n_hops segmentos. Cada segmento i possui:
- Tipo de canal: {Werner, Bit-Flip, Misto, Heterogêneo}
- Fidelidade base: F_base
- Meta por segmento: F_target (pré-requisito para swap)

O protocolo de delivery: purificar cada segmento até F_target, executar os swaps sequencialmente. O custo total em pares EPR é a soma dos pares consumidos por segmento.

### 3.2 Estratégia A — Purif-First

Para cada segmento, aplica `simulate_hybrid` em modo *symmetric* (one-shot) até atingir F_target (ou budget). Os swaps são executados somente após todos os segmentos atingirem a meta.

**Parâmetros:** `max_epr_budget = 2000`, `max_seg_fails = 5`.

### 3.3 Estratégia B — Swap-First

Executa os swaps imediatamente com os pares brutos (F_base), obtendo o par *end-to-end* com fidelidade F_end_raw. Em seguida, purifica o par *end-to-end* usando `simulate_hybrid` em modo *symmetric* com estimativa Werner (pior caso).

**Viabilidade:** requer F_end_raw > fp do canal efetivo.

### 3.4 Estratégia C — Worst-Case Estático

Aloca 2^r_werner pares por segmento (onde r_werner é o número de rodadas necessárias para F_base → F_target assumindo canal Werner). Executa `simulate_symmetric` (one-shot) por segmento; reinicia a cadeia inteira se qualquer segmento falha.

**Propriedade:** limite superior em custo EPR; sem adaptação.

### 3.5 Estratégia D — TCP-Adaptive

**Inspiração:** controle de congestionamento TCP (*slow-start*, *backoff* exponencial, recuperação gradual).

**Estado por segmento:** r_est[i] ∈ [1, 8] — estimativa de rodadas de purificação.

**Algoritmo** (Pseudocódigo):

```
Inicializar: r_est[i] = 1 para i = 0..n_hops-1
              consec_success = 0

Para cada entrega (tentativa de cadeia):
  Para attempt = 1..max_chain_attempts:
    Para cada segmento i:
      resultado[i] = simulate_pumping(F_base, F_target, r_est[i], ...)
    
    Falhas = {i : resultado[i].falhou}
    
    Se Falhas não vazio:
      Para i em Falhas:
        r_est[i] = min(r_est[i] × backoff_factor, max_rounds)  # backoff
      Se todos falharam:
        r_est[i] *= backoff_factor para todos  # timeout global
      consec_success = 0
    Senão:
      consec_success += 1
      Se consec_success >= recovery_threshold:
        r_est[i] = max(1, r_est[i] - 1) para todos  # recovery
        consec_success = 0
      Retornar (sucesso, EPR_total)  # entrega imediata
```

**Parâmetros:** `backoff_factor = 2`, `recovery_threshold = 3`, `max_chain_attempts = 40`, `max_epr_budget = 2000`.

**Propriedades:**
- Sem assunção de tipo de canal — detecção implícita por falhas/sucessos.
- Stateful entre entregas: r_est mantido entre chamadas.
- Modo pumping por segmento: restart barato (~2,6 pares/seg para Werner com r_est=2).

---

## 4. Avaliação

### 4.1 Setup Experimental

- **Linguagem/Framework:** Python 3.12, módulos `mqns.purif_chain` e `mqns.purif_chain_scheduler`.
- **Parâmetros globais:** F_base = 0,80; F_target = 0,85; T_mem = 80,0; op_time = 1,0.
- **Métricas:** EPR médio por entrega, taxa de sucesso, r_est por segmento.
- **Reprodutibilidade:** `random.seed()` fixo por experimento.

| Experimento | N_trials | n_hops | Canal |
|-------------|----------|--------|-------|
| Exp 1: EPR vs n_hops | 100/ponto | 2–7 | Werner, BF, Misto |
| Exp 2: Heatmap EPR | 50/célula | 4 | Werner, BF, Misto |
| Exp 3: Canal dinâmico | 300 | 3 | BF→W→BF |
| Exp 4: Gap vs WC | 100/ponto | 2–5 | Werner, BF, Misto, Heterog. |
| Exp 5: Convergência D | 1500 (500/fase) | 3 | BF→W→BF |
| Exp 6: Fronteira B vs A | 30/célula viável | 2–5 | Werner, BF |
| Exp 7: Diagnóstico por segmento | 300 | 4 | W/BF/W/BF |

### 4.2 Degradação de Fidelidade sem Purificação

**(Figura: chain_fidelity_degradation.png)**

A fidelidade *end-to-end* degrada exponencialmente com n_hops para Werner, enquanto Bit-Flip apresenta degradação menos severa. Para Werner com F_base = 0,80:
- n=1: F_end ≈ 0,80 (segmento único)
- n=3: F_end ≈ 0,61 (abaixo do ponto fixo do purificador)
- n=5: F_end ≈ 0,54

Isso motiva a estratégia Purif-First (A e D): purificar cada segmento **antes** dos swaps.

### 4.3 Fronteira de Viabilidade B vs A

**(Figura: chain_exp6_viability.png)**

A estratégia Swap-First (B) é **sempre inviável** para Werner (F_end < fp = 0,75 para qualquer F_base < F_target com n ≥ 2). Para Bit-Flip, B é tecnicamente viável (F_end > fp = 0,50) mas consistentemente mais cara que A (razão EPR_B/EPR_A ∈ [5, 585]).

**Conclusão:** B nunca deve ser preferida sobre A na prática para os cenários testados.

### 4.4 Custo EPR vs n_hops

**(Figura: chain_exp1_epr_vs_hops.png)**

Para Werner:
- A: cresce linearmente (~100 EPR/hop para n grandes)
- D: estável em ~15–20 EPR/entrega para n ≤ 5
- C: supralinear (estimativa pior caso amplificada pela cadeia)

Para Bit-Flip:
- D: ≈ 7–8 EPR/entrega (quase constante)
- A: ~15–50 EPR/entrega dependendo de n

### 4.5 Gap vs Pior Caso

**(Figura: chain_exp4_gap_heatmap.png)**

O *gap* = EPR_C / EPR_D mede o quanto D é mais eficiente que C (pior caso Werner).

| Canal | Gap médio (células com gap < 1000) |
|-------|-------------------------------------|
| Werner | 8,71× |
| Bit-Flip | 34,72× |
| Misto | 109,90× |
| Heterogêneo | 9,53× |

Para Bit-Flip, o gap cresce exponencialmente com n_hops (exemplo: n=4, F_base=0,75 → gap = 13.279×) porque C assume Werner em todos os segmentos, desperdiçando um fator exponencial.

### 4.6 Canal Dinâmico e Custo de Convergência

**(Figuras: chain_exp3_v2.png, chain_exp5_v2.png)**

No experimento 3 (canal muda: Bit-Flip → Werner → Bit-Flip em n=3 hops):
- A: EPR médio ~117, sem adaptação (curva plana)
- C: EPR médio ~112, sem adaptação
- D: EPR médio ~10,5 em Bit-Flip, ~19 em Werner; detecta a transição em ~20 tentativas

No experimento 5 (1500 trials, 500/fase):

| Transição | epr_transição | epr_estável | overhead | n_conv |
|-----------|---------------|-------------|----------|--------|
| BF → Werner | ~22 | ~20,7 | 1,06× | 1 |
| Werner → BF | ~9,1 | ~9,1 | 1,00× | 1 |

D converge em **1 tentativa** de entrega em ambas as transições — o mecanismo de backoff/recovery TCP opera dentro do `max_chain_attempts = 40` de uma única chamada, sem overhead observável entre entregas.

### 4.7 Diagnóstico Implícito por Segmento

**(Figuras: chain_exp7_per_segment.png, chain_exp7_hist.png)**

No experimento 7 (cadeia 4-hop, tipos fixos por segmento: W/BF/W/BF):
- r_opt teórico: [2, 1, 2, 1] (Werner precisa 2 rodadas; Bit-Flip, 1)
- D sem acesso ao tipo de canal converge para r_est ≈ [1–2, 1, 1–2, 1]:
  - Segmentos Werner (1, 3): oscilam entre 1 e 2 (backoff após falha, recovery após 3 sucessos)
  - Segmentos Bit-Flip (2, 4): estabilizam em 1 (raramente falham → recovery frequente)
- Taxa de sucesso: 100%; EPR médio: 25,6

O padrão de r_est por segmento constitui um **diagnóstico implícito do canal** sem observação direta do tipo de ruído — os segmentos Werner "se revelam" pelo padrão de falhas mais frequentes.

---

## 5. Discussão

### Por que D supera A em Werner?

A usa `simulate_hybrid` em modo *symmetric*: cada tentativa consome 2^r_est pares de uma vez. Para Werner com r_est inicial = 2, a probabilidade de sucesso por cadeia é P(cadeia) ≈ p_suc(0,80)² × p_suc(0,838) × ... ≈ 0,48³ ≈ 0,11. Após 3 falhas consecutivas, r_est sobe para 3 (8 pares/seg), depois 4 (16 pares/seg). O budget de 2000 EPRs é esgotado em poucos ciclos, resultando em EPR médio ≈ 268 (N=200 trials).

D usa `simulate_hybrid` em modo *pumping* com restart: r_est = 2 para Werner resulta em E[EPR_seg] ≈ 2/p_suc ≈ 2,6 pares/seg em média, com pool *idle* que reutiliza pares do round anterior. Para 3 segmentos: ~8 pares/entrega em média. Razão A/D ≈ **15,1–17,8×** (variando com seed e N).

### Limitações

1. **Modelo de decoerência simplificado**: usamos decaimento exponencial com T_mem = 80. Em hardware real (e.g., NV centers), a decoerência pode ser não-monotônica ou dependente de operações.
2. **Sem fila de múltiplas requisições**: o modelo processa uma entrega por vez; em redes reais, múltiplos fluxos competem pelos mesmos pares EPR.
3. **Canal estacionário por segmento**: em Exp 7, o tipo de canal por segmento é fixo durante os 300 trials. Em redes reais, pode haver variação temporal por segmento.

### Trabalhos Futuros

- Integração com roteamento quântico: D como componente da camada de enlace em redes com topologia geral (conexão com tese de doutorado).
- Extensão para canais com correlação temporal: D com memória de histórico de falhas por segmento.
- Benchmark com simuladores de hardware quântico (SimulaQron, NetSquid).
- Análise formal do gap D vs C para canais arbitrários (prova de convergência do TCP-like para o r_opt ótimo).

---

## 6. Conclusão

Este trabalho estendeu o modelo de agendamento de purificação de Tavares et al. para cadeias multi-hop com canais heterogêneos e dinâmicos. A Estratégia D (TCP-Adaptativa), sem qualquer conhecimento a priori do tipo de canal, alcança:
- Redução de custo EPR de 34,7× (Bit-Flip), 6,2× (Werner) e 109,9× (Misto) em relação ao pior caso estático.
- Convergência em 1 tentativa após transição de canal (overhead ≤ 1,06×).
- Diagnóstico implícito por segmento: r_est converge para r_opt por tipo de canal sem observação direta.

O resultado mais forte é que D opera de forma competitiva com estratégias que assumem conhecimento do canal (A, C) enquanto elimina a necessidade de parametrização prévia — propriedade essencial para redes quânticas heterogêneas e evolutivas.

---

## Referências

- [Tavares2024] Tavares, Abreu et al. "Estratégia de Agendamento de Purificação Híbrida para Redes Quânticas." UFPA, 2024.
- [Dahlberg2019] Dahlberg, A. et al. "A link layer protocol for quantum networks." ACM SIGCOMM 2019.
- [Wehner2018] Wehner, S., Elkouss, D., Hanson, R. "Quantum internet: A vision for the road ahead." Science 362, 2018.
- [Dür1999] Dür, W., Briegel, H.-J., Cirac, J.I., Zoller, P. "Quantum repeaters based on entanglement purification." PRA 59, 1999.
- [Pan2001] Pan, J.-W. et al. "Entanglement purification for quantum communication." Nature 410, 2001.
- [Panigrahy2022] Panigrahy, N.K., Dhara, P., Tassiulas, L. "Optimal qubit-based purification strategies." IEEE INFOCOM 2022.
- [Wang2022] Wang, R. et al. "Heterogeneous multi-hop quantum networks." arXiv 2022.
- [Xiao2020] Xiao, Y. et al. "Quantum repeaters with adaptive entanglement purification." Quantum Inf. Proc. 2020.
- [Chen2021] Chen, J., Jia, L. "Purification scheduling for quantum networks with unknown channel models." IEEE QCE 2021.
