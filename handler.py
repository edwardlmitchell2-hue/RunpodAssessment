import base64
import runpod
import torch
from diffusers import FluxPipeline

# Loaded once per worker from the weights baked into the image.
pipe = FluxPipeline.from_pretrained("/models/flux1-dev", torch_dtype=torch.bfloat16).to("cuda")

def handler(job):
    image = pipe(
        job["input"]["prompt"],
        num_inference_steps=28,
        guidance_scale=3.5,
    ).images[0]

    image.save("/tmp/output.png")
    with open("/tmp/output.png", "rb") as f:
        return {"image_base64": base64.b64encode(f.read()).decode()}

runpod.serverless.start({"handler": handler})
