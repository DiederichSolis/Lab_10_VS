# =============================================================================
# CC3182 – Visión por Computadora | Laboratorio 10 - Task 1
# =============================================================================

import torch
import matplotlib.pyplot as plt
from diffusers import StableDiffusionPipeline
from PIL import Image
import numpy as np

# %% CELDA 3 - Cargar el modelo Stable Diffusion v1.5 en GPU
print("Cargando modelo Stable Diffusion v1.5...")

device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
dtype = torch.float16 if device == "cuda" else torch.float32

pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=dtype,
    safety_checker=None,
    requires_safety_checker=False,
)
pipe = pipe.to(device)

print(f" Modelo cargado en {device.upper()}.")

# %% CELDA 4 - Definir parámetros y callback de captura
NUM_STEPS = 20
SEED = 42

PROMPT = (
    "A highly detailed cinematic and futuristic fruit glowing in a cyberpunk "
    "laboratory, neon lights, 4k resolution"
)

# Pasos donde capturar los latentes
CAPTURE_STEPS = {4, 10, 16, 20}

# Almacén de latentes capturados
captured_latents = {}

def capture_latents_callback(pipe, step_index, timestep, callback_kwargs):

    current_step = step_index + 1  # Convertir a 1-indexed

    if current_step in CAPTURE_STEPS:
        latent = callback_kwargs["latents"].detach().clone().cpu()
        captured_latents[current_step] = latent
        print(f"  → Latente capturado en paso {current_step}/{NUM_STEPS} "
              f"| timestep={timestep:.0f} | shape={tuple(latent.shape)}")

    return callback_kwargs

# %% CELDA 5 - Ejecutar el pipeline con captura de latentes
print(f"Prompt: \"{PROMPT}\"")
print(f"Pasos de inferencia: {NUM_STEPS}")
print(f"Seed: {SEED}")
print(f"Pasos a capturar: {sorted(CAPTURE_STEPS)}")
print("-" * 60)

generator = torch.manual_seed(SEED)

result = pipe(
    prompt=PROMPT,
    num_inference_steps=NUM_STEPS,
    generator=generator,
    callback_on_step_end=capture_latents_callback,
)

print(f"\n Generación completa. Latentes capturados: {sorted(captured_latents.keys())}")

# %% CELDA 6 - Decodificar latentes con el VAE

scaling_factor = pipe.vae.config.scaling_factor
print(f"Scaling factor del VAE: {scaling_factor}")
print("Decodificando latentes capturados...\n")

decoded_images = {}

for step_num in sorted(captured_latents.keys()):
    # Mover latente al dispositivo y dtype correspondiente
    latent = captured_latents[step_num].to(dtype=dtype, device=device)

    # Dividir por scaling_factor para revertir la escala interna
    latent_scaled = latent / scaling_factor

    # Decodificar sin gradientes (inferencia)
    with torch.no_grad():
        decoded = pipe.vae.decode(latent_scaled).sample

    # Normalizar de [-1, 1] a [0, 1]
    decoded = (decoded / 2 + 0.5).clamp(0, 1)

    # Convertir tensor → numpy → PIL Image
    image_np = decoded.cpu().permute(0, 2, 3, 1).float().numpy()[0]
    image_pil = Image.fromarray((image_np * 255).astype(np.uint8))

    decoded_images[step_num] = image_pil
    print(f"  → Paso {step_num} decodificado exitosamente ({image_pil.size})")

# %% CELDA 7 - Visualizar la cuadrícula de evolución
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
fig.suptitle(
    "Evolución del Proceso de Difusión – Espacio Latente → Píxeles",
    fontsize=16,
    fontweight="bold",
    y=1.02
)

step_labels = {
    4:  "Paso 4/20\n(Ruido Alto – Etapa Inicial)",
    10: "Paso 10/20\n(Ruido Medio – Estructura)",
    16: "Paso 16/20\n(Ruido Bajo – Refinamiento)",
    20: "Paso 20/20\n(Imagen Final)"
}

for idx, step_num in enumerate(sorted(decoded_images.keys())):
    ax = axes[idx]
    ax.imshow(decoded_images[step_num])
    ax.set_title(step_labels[step_num], fontsize=12, pad=10)
    ax.axis("off")

plt.tight_layout()
plt.savefig("task1_evolucion_difusion.png", dpi=150, bbox_inches="tight")
plt.show()

print(" Cuadrícula guardada como: task1_evolucion_difusion.png")

# %% CELDA 8 - Guardar imágenes individuales
for step_num, img in decoded_images.items():
    filename = f"task1_step_{step_num:02d}.png"
    img.save(filename)
    print(f"  → {filename}")

print("\n Todas las imágenes guardadas.")
