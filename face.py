from diffusers import StableDiffusionPipeline
import torch

model_id = "SG161222/Realistic_Vision_V6.0_B1_noVAE"

# pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
# pipe = pipe.to("cuda")  # usa GPU (necessário para performance)

pipe = StableDiffusionPipeline.from_pretrained("modelo")
pipe = pipe.to("cpu")
pipe.enable_attention_slicing()

prompt = "A realistic portrait of a 30-year-old African male with short hair, slight beard, wearing a suit, studio background"

image = pipe(prompt).images[0]
image.show()
