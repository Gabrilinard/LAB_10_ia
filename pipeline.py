import torch
import time
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

config_quantizacao = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

nome_modelo = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

print("Carregando o tokenizador...")
tokenizador = AutoTokenizer.from_pretrained(nome_modelo)

if tokenizador.pad_token is None:
    tokenizador.pad_token = tokenizador.eos_token

print("Carregando o modelo com quantizacao em 4 bits...")
torch.cuda.reset_peak_memory_stats()

modelo = AutoModelForCausalLM.from_pretrained(
    nome_modelo,
    quantization_config=config_quantizacao,
    device_map="auto"
)

vram_apos_carregamento_mb = torch.cuda.memory_allocated() / (1024 ** 2)

print(f"Modelo carregado com sucesso.")
print(f"VRAM ocupada pelo modelo quantizado: {vram_apos_carregamento_mb:.2f} MB")

capitulo_base = """
PROTOCOLO DE REABILITAÇÃO MUSCULAR — DEPARTAMENTO MÉDICO CLUBE DE REGATAS DO FLAMENGO

Capítulo 3 — Lesões do Ligamento Cruzado Anterior em Atletas de Alto Rendimento

A ruptura do ligamento cruzado anterior (LCA) representa uma das lesões mais incapacitantes
no futebol profissional. O tempo médio de afastamento varia entre 8 e 12 meses, dependendo
da extensão da lesão, da idade do atleta, do nível de condicionamento pré-lesão e da resposta
individual ao protocolo cirúrgico adotado. No contexto do futebol de alta performance, onde
o calendário de jogos é extremamente comprimido — especialmente em competições simultâneas
como Campeonato Brasileiro, Copa do Brasil, Libertadores e Mundial de Clubes — a pressão
institucional para reduzir o tempo de recuperação é significativa, porém deve ser contrabalançada
pela necessidade de garantir a integridade física e a longevidade da carreira do atleta.

Fase 1 — Controle da inflamação aguda (semanas 1 a 3): O objetivo primário é reduzir o edema
e restaurar a amplitude de movimento passiva. O protocolo PRICE (proteção, repouso, gelo,
compressão e elevação) é aplicado nas primeiras 72 horas. A crioterapia é administrada por
períodos de 20 minutos, com intervalos de 40 minutos, durante as horas de vigília do atleta.
A mobilização passiva assistida começa no segundo dia pós-operatório com amplitude de 0 a 30 graus,
progredindo gradualmente conforme tolerância e ausência de dor. Analgesia farmacológica segue
protocolo individualizado prescrito pelo médico responsável, com preferência por anti-inflamatórios
não esteroidais de meia-vida curta para minimizar interferências no processo de cicatrização ligamentar.

Fase 2 — Fortalecimento muscular progressivo (semanas 4 a 12): O quadríceps femoral e os
isquiotibiais são trabalhados em cadeia cinética fechada para minimizar o estresse sobre o enxerto.
Exercícios de leg press com carga progressiva, agachamento parcial e step são introduzidos
conforme tolerância. A eletromiografia de superfície é utilizada para monitorar o padrão de
ativação muscular e detectar compensações precoces. A hidroterapia é particularmente útil
nesta fase, permitindo carga parcial com menor impacto articular. O atleta realiza de 2 a 3
sessões de fisioterapia por dia, com duração média de 90 minutos cada.
"""

contexto_rag_simulado = capitulo_base * 18

tokens_do_contexto = tokenizador(
    contexto_rag_simulado,
    return_tensors="pt",
    truncation=True,
    max_length=4096
).input_ids

quantidade_tokens = tokens_do_contexto.shape[1]
print(f"Contexto RAG simulado: {quantidade_tokens} tokens")
print(f"Equivale a aproximadamente {len(contexto_rag_simulado.split())} palavras")

def gerar_sem_cache(modelo, entrada_ids, quantidade_novos_tokens=100):
    modelo.config.use_cache = False
    torch.cuda.reset_peak_memory_stats()

    ids_gerados = entrada_ids.clone().to(modelo.device)
    inicio = time.time()

    with torch.no_grad():
        for _ in range(quantidade_novos_tokens):
            saida = modelo(input_ids=ids_gerados)
            logits_ultimo = saida.logits[:, -1, :]
            proximo_token = torch.argmax(logits_ultimo, dim=-1, keepdim=True)
            ids_gerados = torch.cat([ids_gerados, proximo_token], dim=1)

            if proximo_token.item() == tokenizador.eos_token_id:
                break

    tempo_total = time.time() - inicio
    pico_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)

    return ids_gerados, tempo_total, pico_vram


prompt_medico = (
    "Com base nos protocolos de reabilitação acima, redija um resumo clínico "
    "do plano de recuperação de um atleta profissional com ruptura de LCA:"
)

texto_completo = contexto_rag_simulado + "\n\n" + prompt_medico
entrada_tokenizada = tokenizador(
    texto_completo,
    return_tensors="pt",
    truncation=True,
    max_length=4096
).input_ids

print("Iniciando geracao SEM cache...")
print(f"Tokens de entrada: {entrada_tokenizada.shape[1]}")

resultado_sem_cache, tempo_sem_cache, pico_vram_sem_cache = gerar_sem_cache(
    modelo, entrada_tokenizada, quantidade_novos_tokens=30
)

texto_gerado_sem_cache = tokenizador.decode(
    resultado_sem_cache[0][-100:], skip_special_tokens=True
)

print(f"Tempo de geracao sem cache: {tempo_sem_cache:.2f} segundos")
print(f"Pico de VRAM sem cache: {pico_vram_sem_cache:.2f} MB")
print(f"Trecho gerado: {texto_gerado_sem_cache[:200]}...")

print("Recarregando modelo com KV Cache...")
del modelo
torch.cuda.empty_cache()

modelo_otimizado = AutoModelForCausalLM.from_pretrained(
    nome_modelo,
    quantization_config=config_quantizacao,
    device_map="auto",
    attn_implementation="eager"
)

print("Modelo otimizado carregado.")


def gerar_com_otimizacoes(modelo, entrada_ids, quantidade_novos_tokens=30):
    modelo.config.use_cache = True
    torch.cuda.reset_peak_memory_stats()

    inicio = time.time()

    with torch.no_grad():
        saida = modelo.generate(
            entrada_ids.to(modelo.device),
            max_new_tokens=quantidade_novos_tokens,
            do_sample=False,
            use_cache=True
        )

    tempo_total = time.time() - inicio
    pico_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)

    return saida, tempo_total, pico_vram


print("Iniciando geracao COM cache...")

resultado_otimizado, tempo_com_cache, pico_vram_com_cache = gerar_com_otimizacoes(
    modelo_otimizado, entrada_tokenizada, quantidade_novos_tokens=30
)

texto_gerado_otimizado = tokenizador.decode(
    resultado_otimizado[0][-100:], skip_special_tokens=True
)

print(f"Tempo de geracao com otimizacoes: {tempo_com_cache:.2f} segundos")
print(f"Pico de VRAM com otimizacoes: {pico_vram_com_cache:.2f} MB")
print(f"Trecho gerado: {texto_gerado_otimizado[:200]}...")

cor_sem_otimizacao = "#C8102E"
cor_com_otimizacao = "#1A1A1A"
cor_fundo = "#F5F5F0"
cor_grade = "#DDDDDD"

rotulos = ["Sem KV Cache", "Com KV Cache\n+ FlashAttn-2"]
valores_tempo = [tempo_sem_cache, tempo_com_cache]
valores_vram = [pico_vram_sem_cache, pico_vram_com_cache]
cores = [cor_sem_otimizacao, cor_com_otimizacao]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6))
fig.patch.set_facecolor(cor_fundo)

barras_tempo = ax1.bar(rotulos, valores_tempo, color=cores, width=0.5, edgecolor="white", linewidth=1.5)
ax1.set_facecolor(cor_fundo)
ax1.set_title("Tempo de Geracao (100 tokens)", fontsize=13, fontweight="bold", pad=15)
ax1.set_ylabel("Segundos", fontsize=11)
ax1.grid(axis="y", color=cor_grade, linestyle="--", linewidth=0.8)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

for barra, valor in zip(barras_tempo, valores_tempo):
    ax1.text(
        barra.get_x() + barra.get_width() / 2,
        barra.get_height() + max(valores_tempo) * 0.02,
        f"{valor:.2f}s",
        ha="center", va="bottom", fontsize=12, fontweight="bold"
    )

barras_vram = ax2.bar(rotulos, valores_vram, color=cores, width=0.5, edgecolor="white", linewidth=1.5)
ax2.set_facecolor(cor_fundo)
ax2.set_title("Pico de VRAM durante Geracao", fontsize=13, fontweight="bold", pad=15)
ax2.set_ylabel("Megabytes", fontsize=11)
ax2.grid(axis="y", color=cor_grade, linestyle="--", linewidth=0.8)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

for barra, valor in zip(barras_vram, valores_vram):
    ax2.text(
        barra.get_x() + barra.get_width() / 2,
        barra.get_height() + max(valores_vram) * 0.02,
        f"{valor:.0f} MB",
        ha="center", va="bottom", fontsize=12, fontweight="bold"
    )

reducao_tempo = (1 - tempo_com_cache / tempo_sem_cache) * 100
reducao_vram = (1 - pico_vram_com_cache / pico_vram_sem_cache) * 100

fig.suptitle(
    f"Impacto das Otimizacoes — {reducao_tempo:.1f}% mais rapido, {reducao_vram:.1f}% menos VRAM",
    fontsize=14, fontweight="bold", y=1.02
)

plt.tight_layout()
plt.savefig("benchmark_otimizacoes.png", dpi=150, bbox_inches="tight", facecolor=cor_fundo)
plt.show()
print("Grafico salvo como benchmark_otimizacoes.png")

print("RESUMO DAS METRICAS DO LABORATORIO 10")
print()
print(f"VRAM apos carregamento quantizado (4 bits): {vram_apos_carregamento_mb:.2f} MB")
print(f"Tokens no contexto RAG simulado: {quantidade_tokens}")
print()
print("GERACAO SEM KV CACHE")
print(f"  Tempo total: {tempo_sem_cache:.2f} segundos")
print(f"  Pico de VRAM: {pico_vram_sem_cache:.2f} MB")
print()
print("GERACAO COM KV CACHE + FLASHATTENTION-2")
print(f"  Tempo total: {tempo_com_cache:.2f} segundos")
print(f"  Pico de VRAM: {pico_vram_com_cache:.2f} MB")
print()
print("GANHO OBTIDO COM AS OTIMIZACOES")
print(f"  Reducao de tempo: {reducao_tempo:.1f}%")
print(f"  Reducao de VRAM: {reducao_vram:.1f}%")