# 📈 Quanto maior, melhor? Leis de escala de um mini-LLM em português

> Treinei do zero uma família de modelos de linguagem em português, de 1 a 55 milhões de parâmetros (19 treinos), para medir como a perda cai com o tamanho do modelo, com os dados e com a computação, e qual é a melhor forma de gastar um orçamento fixo de FLOPs. É uma versão em miniatura do estudo **Chinchilla** (DeepMind, 2022), rodada em GPUs gratuitas do Kaggle.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/🤗_tokenizers_·_datasets-FFD21E)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle_T4_×2-20BEFF?logo=kaggle&logoColor=white)

**Resultados interativos:** https://samarapalomalr.github.io/mini-llm-escala-pt/

## A pergunta

Com um orçamento fixo de computação C, vale mais treinar um modelo grande com pouco texto ou um pequeno com muito texto? Os estudos de leis de escala mostram que a perda segue leis de potência e que existe uma alocação ótima:

- **Kaplan et al. (2020):** perda ∝ N^−α, D^−β e C^−γ.
- **Hoffmann et al. (2022, Chinchilla):** N_opt ∝ C^0,49 e D_opt ∝ C^0,51, ou seja, cerca de **20 tokens por parâmetro**.

Este projeto mede esses expoentes em português, com modelos pequenos o bastante para caber em GPUs gratuitas.

## Desenho do experimento

| | |
|---|---|
| **Dados** | Wikipédia em português (`wikimedia/wikipedia`, dump 20231101.pt), artigos de validação separados |
| **Tokenizador** | BPE em nível de byte com 8.192 tokens, treinado em português (comparado com o GPT-2) |
| **Modelos** | 8 formas usadas (3 a 10 camadas), de 1,1 M a 55 M de parâmetros no total (0,33 M a 50 M sem embeddings); transformer estilo LLaMA (RMSNorm, RoPE, SwiGLU, embeddings amarrados), contexto 512 |
| **Orçamentos** | 10¹⁵, 3·10¹⁵, 10¹⁶, 3·10¹⁶ (fase `base`) e 10¹⁷ FLOPs (fase `extra`), com 3 a 5 tamanhos por orçamento |
| **Treino** | AdamW (β = 0,9/0,95, wd 0,1), aquecimento + cosseno até 10% **ajustado ao fim de cada treino**, lote de 32.768 tokens, precisão mista |
| **FLOPs** | 3 × (2N + 2dV + 2·L·ctx·d) por token: inclui a projeção no vocabulário e a atenção, que pesam muito em modelos pequenos |
| **Ajustes** | **Abordagem 2:** parábolas IsoFLOP em log N → N_opt(C), D_opt(C), com IC 95% por bootstrap. **Abordagem 3:** L(N, D) = E + A/N^α + B/D^β com perda de Huber sobre log L e busca em grade de inicializações |

## Resultados

19 treinos nos orçamentos de 10¹⁵ a 3·10¹⁶ FLOPs, ~9,5 h de GPU T4 no Kaggle. Melhor modelo: `C3e16_m` (perda 2,85; 1,16 bit por byte).

| | Este estudo | Chinchilla | Kaplan |
|---|---|---|---|
| N_opt ∝ C^a, contando **todos** os parâmetros | **a = 0,62** (IC 95%: 0,54–0,67) | 0,49 | |
| N_opt ∝ C^a, **sem** embeddings | **a = 0,79** (IC 95%: 0,64–0,90) | | 0,73 |
| D_opt ∝ C^b | b = 0,40 (IC 95%: 0,34–0,47) | 0,51 | |
| Tokens por parâmetro no ótimo | 30 → 13 | ≈ 20 | |

- **Kaplan × Chinchilla em miniatura:** com os mesmos treinos, contar ou não os embeddings muda o expoente de um valor próximo ao de Kaplan para um mais próximo do Chinchilla, como explicam Pearce & Song (2024). O que sobra de diferença é compatível com Porian et al. (2024): a taxa de aprendizado aqui não foi ajustada para cada tamanho.
- **Tokenizador:** o BPE treinado em português usa 1,71 token por palavra, contra 2,17 do GPT-2 (≈ 21% menos tokens para o mesmo texto).
- **Limitações:** só 1,5 ordem de grandeza de computação; no ajuste L(N, D) o termo dos dados (β ≈ 0,87) ficou pouco determinado.

## Como rodar

### 1. Treinos no Kaggle (GPU grátis)

1. Crie um notebook no Kaggle e importe [`notebooks/kaggle_treino.ipynb`](notebooks/kaggle_treino.ipynb) (**File → Import Notebook**).
2. Em *Session options*, escolha **GPU T4 x2** e ligue a **Internet**.
3. Clique em **Save Version → Save & Run All (Commit)**. A fase `base` leva ~4–5 h; dá para fechar o navegador.
4. Na versão salva, aba **Output**, baixe `resultados_base.zip` (e `checkpoints_base.zip`, se quiser os modelos).
5. Opcional: mude `FASE = "extra"` e rode de novo para o orçamento de 10¹⁷ FLOPs (~9 h).

### 2. Análise e site (no seu computador)

```bash
pip install numpy scipy pytest
unzip resultados_base.zip            # cria results/
unzip -o resultados_extra.zip        # se rodou a fase extra
python -m escala.export              # ajusta as leis e gera site/data/results.json
cd site && python3 -m http.server 8000
```

Sem os treinos, `python -m escala.export --simulated` gera dados simulados de uma lei conhecida, só para ver o site funcionando. O site mostra um aviso nesse caso.

### Comandos úteis

```bash
python -m escala.plan --phase base      # lista os treinos, tokens e tempo estimado
python -m escala.train --smoke          # teste de ponta a ponta em ~1 min
python -m escala.train --run C1e16_m    # um treino específico
python -m pytest -q tests               # testes (o ajuste recupera uma lei conhecida)
```

## Estrutura

```
escala/
├── config.py     # formas dos modelos, orçamentos, caminhos
├── flops.py      # contagem de parâmetros e FLOPs (sem PyTorch)
├── plan.py       # plano IsoFLOP e divisão entre GPUs
├── data.py       # Wikipédia PT → tokenizador BPE → train.bin / val.bin
├── model.py      # transformer estilo LLaMA
├── train.py      # treino com orçamento fixo, curvas, bits por byte e amostras
├── run_plan.py   # executa uma fase numa GPU, pulando o que já terminou
├── tokstats.py   # tokenizador PT × GPT-2 (tokens por palavra)
├── fit.py        # abordagens 2 e 3, bootstrap, alocação ótima
├── export.py     # junta tudo em site/data/results.json
└── synthetic.py  # resultados simulados para testes
notebooks/kaggle_treino.ipynb
site/             # artigo interativo (HTML/CSS/JS, gráficos em Canvas)
tests/
```

## Publicar o site

O site é publicado no GitHub Pages pelo workflow `.github/workflows/pages.yml` a cada push que altera `site/` (em Settings → Pages, Source = GitHub Actions).

## Referências

- J. Kaplan et al. *Scaling Laws for Neural Language Models*. arXiv:2001.08361 (2020).
- J. Hoffmann et al. *Training Compute-Optimal Large Language Models*. NeurIPS (2022).
- N. Muennighoff et al. *Scaling Data-Constrained Language Models*. NeurIPS (2023).
- H. Touvron et al. *LLaMA: Open and Efficient Foundation Language Models*. arXiv:2302.13971 (2023).
- T. Pearce e J. Song. *Reconciling Kaplan and Chinchilla Scaling Laws*. TMLR (2024). arXiv:2406.12907
- T. Porian et al. *Resolving Discrepancies in Compute-Optimal Scaling of Language Models*. NeurIPS (2024). arXiv:2406.19146

## Autora

**Samara Paloma**, Ciência da Computação (UFOP) · [LinkedIn](https://www.linkedin.com/in/samara-paloma-831a2742a/) · [Portfólio](https://data-ai-portfolio-425i.vercel.app)
