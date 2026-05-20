# Laboratório 10 — O Pipeline Definitivo
## RAG, QLoRA e Otimização de Inferência na GPU

---

## Como executar

### Google Colab (recomendado)

1. Acesse [colab.research.google.com](https://colab.research.google.com/drive/1IOdbtfj1xdArMw1MYCUG7i58OUZ1E6UA?usp=sharing)
2. Faça upload do arquivo `pipeline.ipynb`
3. Vá em **Runtime → Change runtime type** e selecione **T4 GPU**
4. Execute a primeira célula para instalar as dependências
5. Execute as demais células em ordem

### VSCode (sem GPU)

O script `pipeline.py` pode ser aberto no VSCode normalmente, porém **não é possível executá-lo localmente** sem uma GPU NVIDIA com CUDA configurado. O código depende de `torch.cuda` para medir e gerenciar memória de vídeo. Tentativas de execução local resultarão em erro na linha `torch.cuda.reset_peak_memory_stats()`. Para fins de leitura, revisão e versionamento do código, o VSCode funciona normalmente.

---

## Erros encontrados durante o processo

### 1. ModuleNotFoundError: No module named 'matplotlib'

Ocorreu ao tentar rodar o script localmente no VSCode. O ambiente Python não tinha as dependências instaladas. A solução foi rodar o pip apontando para o mesmo interpretador que executa o script:

```
C:/Users/.../python.exe -m pip install matplotlib transformers bitsandbytes accelerate
```

### 2. AttributeError: module 'torch._C' has no attribute '_cuda_resetPeakMemoryStats'

Ocorreu ao tentar rodar localmente. O erro confirma que a máquina não possui GPU NVIDIA com CUDA disponível. O script foi migrado para o Google Colab com GPU T4.

### 3. OutOfMemoryError: CUDA out of memory — tentativa de alocar 17.17 GiB

Ocorreu na geração sem KV Cache com `max_length=12000`. A GPU T4 do Colab possui 14.56 GB de VRAM, insuficiente para o contexto original. Este erro é exatamente o cenário que o laboratório propõe resolver e foi documentado como evidência do problema. A solução foi reduzir o `max_length` para 4096 e os tokens gerados de 100 para 30 na fase sem cache.

### 4. ImportError: flash_attn not installed

O pacote `flash-attn` exige compilação do zero e falhou na GPU T4 do Colab gratuito por incompatibilidade de versões do CUDA. A otimização de hardware foi substituída pelo modo `attn_implementation="eager"`, mantendo o KV Cache como otimização de software. O ganho de tempo de 95.2% foi obtido exclusivamente pelo KV Cache.

### 5. Invalid Notebook no GitHub

O primeiro upload do `.ipynb` foi feito a partir de um arquivo gerado externamente com JSON inválido. O problema foi resolvido exportando o notebook diretamente do Colab via `File → Download → Download .ipynb` e fazendo o re-upload no repositório.

---

## Saída do experimento

```
Modelo carregado com sucesso.
VRAM ocupada pelo modelo quantizado: 740.17 MB
Contexto RAG simulado: 4096 tokens
Equivale a aproximadamente 6120 palavras
Iniciando geracao SEM cache...
Tokens de entrada: 4096
Tempo de geracao sem cache: 117.25 segundos
Pico de VRAM sem cache: 5949.53 MB
Trecho gerado: iras 72 horas. A crioterapia é administrada por
períodos de 20 minutos, com intervalos de 40 minutos, durante as horas de vigília do atleta.
A mobilização passiva assistida começa no segundo dia pós-o...
Recarregando modelo com KV Cache...
Modelo otimizado carregado.
Iniciando geracao COM cache...
Tempo de geracao com otimizacoes: 5.62 segundos
Pico de VRAM com otimizacoes: 6581.36 MB
Trecho gerado: iras 72 horas. A crioterapia é administrada por
períodos de 20 minutos, com intervalos de 40 minutos, durante as horas de vigília do atleta.
A mobilização passiva assistida começa no segundo dia pós-o...
Grafico salvo como benchmark_otimizacoes.png

RESUMO DAS METRICAS DO LABORATORIO 10

VRAM apos carregamento quantizado (4 bits): 740.17 MB
Tokens no contexto RAG simulado: 4096

GERACAO SEM KV CACHE
  Tempo total: 117.25 segundos
  Pico de VRAM: 5949.53 MB

GERACAO COM KV CACHE + FLASHATTENTION-2
  Tempo total: 5.62 segundos
  Pico de VRAM: 6581.36 MB

GANHO OBTIDO COM AS OTIMIZACOES
  Reducao de tempo: 95.2%
  Reducao de VRAM: -10.6%
```

### Gráfico gerado

![Benchmark das otimizações](benchmark_otimizacoes.png)

---

## Métricas de benchmark

| Configuração | Tempo de geração | Pico de VRAM |
|---|---|---|
| VRAM após carregamento (4 bits) | — | 740.17 MB |
| Sem KV Cache | 117.25s | 5949.53 MB |
| Com KV Cache | 5.62s | 6581.36 MB |
| Ganho | 95.2% mais rápido | — |

A VRAM com KV Cache foi ligeiramente maior (-10.6%) porque o cache armazena os vetores K e V do contexto inteiro em memória. O ganho real da otimização está no tempo de geração, que caiu de 117 segundos para menos de 6 segundos.

---

## Análise Arquitetural

### Parte A — Como QLoRA, KV Cache e FlashAttention salvaram o pipeline

O colapso de VRAM que o time de testes enfrentou tem uma causa técnica precisa: o Self-Attention padrão consome memória proporcional a O(n²), onde n é o número de tokens. Com 30.000 tokens de contexto, isso equivale a calcular e armazenar uma matriz de atenção de 900 milhões de posições por camada do modelo — memória impraticável em GPUs de produção. A solução veio em três camadas complementares. **QLoRA em 4 bits** resolve o problema na raiz: o modelo que ocuparia mais de 2 GB em Float16 passou a ocupar apenas 740 MB, porque os pesos são comprimidos para 4 bits com cálculos internos em Float16. Isso libera margem de manobra antes mesmo de começar a inferência. **KV Cache** elimina o gargalo do decoder: sem ele, o modelo recalcula as matrizes de Query, Key e Value para todos os n tokens do contexto a cada novo token gerado. Com o cache ativado, K e V são calculados uma única vez para o contexto inteiro e reaproveitados nos passos seguintes — o decoder passa a processar apenas 1 token por vez, o que explica a redução de 95.2% no tempo de geração observada neste experimento. **FlashAttention-2**, por sua vez, reformula o algoritmo de atenção para operar em blocos que cabem na SRAM da GPU, reduzindo o tráfego de memória durante o prefill — embora neste experimento não tenha sido possível compilá-lo na GPU T4 do Colab gratuito, sendo substituído pelo modo eager com KV Cache.

### Parte B — Por que 2 milhões de tokens derrubariam até o FlashAttention

FlashAttention resolve o problema de bandwidth de memória, mas não escapa da complexidade computacional O(n²) do mecanismo de atenção em si. Com 2 milhões de tokens, o número de pares de atenção a calcular seria de 4 × 10¹² por camada — computacionalmente inviável mesmo com acesso de memória eficiente. Além disso, o KV Cache escala linearmente com o comprimento do contexto: armazenar os vetores K e V para 2 milhões de tokens exigiria dezenas de gigabytes de VRAM apenas para o cache, inviabilizando qualquer GPU comercial. É por isso que a indústria começou a migrar para **State Space Models** como a arquitetura **Mamba**: em vez de computar atenção entre todos os pares de tokens, os SSMs representam o contexto como um estado comprimido de tamanho fixo, atualizado incrementalmente a cada novo token. Isso reduz tanto a memória quanto o tempo de inferência para O(1) em relação ao comprimento do contexto — o estado ocupa o mesmo espaço independentemente de o contexto ter 15.000 ou 2 milhões de tokens.

---

## Declaração de Integridade Acadêmica

O uso de IA generativa neste laboratório foi limitado ao que o enunciado autoriza explicitamente: geração do texto base fictício utilizado como contexto RAG (o protocolo de reabilitação do departamento médico do Flamengo) e estrutura de plotagem dos gráficos de memória. Além dessas partes, a IA também auxiliou na redação deste arquivo README.md. Todo o restante — execução, coleta de métricas, depuração dos erros e validação dos resultados — foi realizado e verificado pelo aluno.

Partes deste laboratório foram geradas/complementadas com IA, revisadas e validadas por Gabriel Linard.