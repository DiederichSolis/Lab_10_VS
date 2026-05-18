import time
import torch
from diffusers import StableDiffusionPipeline, AutoPipelineForText2Image
import matplotlib.pyplot as plt

def get_vram_usage(device):
    """
    Retorna la memoria de video asignada en MB.
    Soporta CUDA y MPS (Mac).
    """
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    elif device == "mps":
        # En MPS usamos current_allocated_memory
        return torch.mps.current_allocated_memory() / (1024 ** 2)
    else:
        return 0.0

def main():
    # Parámetros compartidos
    PROMPT = (
        "A highly detailed cinematic and futuristic fruit glowing in a cyberpunk "
        "laboratory, neon lights, 4k resolution"
    )
    SEED = 42

    # Determinar dispositivo
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.float16 if device == "cuda" else torch.float32

    print("=== TASK 2: TRADE-OFF EN PRODUCCIÓN ===\n")
    print(f"Usando el dispositivo: {device.upper()}\n")

    print("--- INICIANDO ESCENARIO A (Modelo Estándar) ---")
    pipe_a = StableDiffusionPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe_a = pipe_a.to(device)

    # Limpiar memoria antes de medir
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()

    generator_a = torch.manual_seed(SEED)
    steps_a = 50

    start_time_a = time.time()
    result_a = pipe_a(
        prompt=PROMPT,
        num_inference_steps=steps_a,
        generator=generator_a
    ).images[0]
    end_time_a = time.time()

    time_a = end_time_a - start_time_a
    vram_a = get_vram_usage(device)

    print(f"Escenario A Terminado.")
    print(f"Tiempo: {time_a:.2f} segundos | VRAM: {vram_a:.2f} MB\n")

    # Liberar memoria para el Escenario B
    del pipe_a
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()

    print("--- INICIANDO ESCENARIO B (Modelo Destilado SD-Turbo) ---")
    pipe_b = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sd-turbo",
        torch_dtype=dtype,
        variant="fp16" if device == "cuda" else None,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe_b = pipe_b.to(device)

    # Limpiar memoria antes de medir
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()

    generator_b = torch.manual_seed(SEED)
    steps_b = 4

    start_time_b = time.time()
    result_b = pipe_b(
        prompt=PROMPT,
        num_inference_steps=steps_b,
        generator=generator_b,
        guidance_scale=0.0 # SD-Turbo recomienda guidance_scale = 0 para menos pasos
    ).images[0]
    end_time_b = time.time()

    time_b = end_time_b - start_time_b
    vram_b = get_vram_usage(device)

    print(f"Escenario B Terminado.")
    print(f"Tiempo: {time_b:.2f} segundos | VRAM: {vram_b:.2f} MB\n")

    # Guardar imágenes individuales
    result_a.save("task2_escenario_A_50pasos.png")
    result_b.save("task2_escenario_B_4pasos.png")

   
    print("======================================================")
    print("RESULTADOS - TABLA COMPARATIVA:")
    print("======================================================")
    print(f"{'Modelo':<25} | {'Pasos':<5} | {'Tiempo (seg)':<12} | {'VRAM (MB)'}")
    print("-" * 65)
    print(f"{'Estándar (SD 1.5)':<25} | {steps_a:<5} | {time_a:<12.2f} | {vram_a:.2f}")
    print(f"{'Destilado (SD-Turbo)':<25} | {steps_b:<5} | {time_b:<12.2f} | {vram_b:.2f}")
    print("======================================================\n")

    # Visualización lado a lado
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    fig.suptitle(
        "Comparación de Producción: SD Estándar vs Modelo Destilado (Turbo)",
        fontsize=14,
        fontweight="bold"
    )

    axes[0].imshow(result_a)
    axes[0].set_title(f"Escenario A (SD 1.5)\n50 Pasos\nTiempo: {time_a:.2f}s | VRAM: {vram_a:.0f} MB")
    axes[0].axis("off")

    axes[1].imshow(result_b)
    axes[1].set_title(f"Escenario B (SD-Turbo)\n4 Pasos\nTiempo: {time_b:.2f}s | VRAM: {vram_b:.0f} MB")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig("task2_comparacion_produccion.png", dpi=150, bbox_inches="tight")
    print("Cuadrícula guardada como: task2_comparacion_produccion.png")

if __name__ == "__main__":
    main()
