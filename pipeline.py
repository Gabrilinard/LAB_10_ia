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