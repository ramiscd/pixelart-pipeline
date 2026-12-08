"""Geração com diffusers: SD 1.5 + LoRA(s) de pixel art + LCM-LoRA (poucos steps)."""

from __future__ import annotations

import time
from contextlib import contextmanager

import torch
from PIL import Image

from .device import DeviceInfo

LCM_LORA = "latent-consistency/lcm-lora-sdv1-5"


def _load_peft_unet_adapter(pipe, repo: str, name: str) -> None:
    """Carrega um adapter salvo com PEFT (adapter_config.json + adapter_model.safetensors)
    como adapter nomeado do UNet, para combinar com o LCM-LoRA via set_adapters."""
    import json

    from huggingface_hub import hf_hub_download
    from peft import LoraConfig, set_peft_model_state_dict
    from safetensors.torch import load_file

    cfg = json.loads(open(hf_hub_download(repo, "adapter_config.json"), encoding="utf-8").read())
    lora_cfg = LoraConfig(
        r=cfg["r"],
        lora_alpha=cfg["lora_alpha"],
        target_modules=cfg["target_modules"],
        init_lora_weights=False,
    )
    pipe.unet.add_adapter(lora_cfg, adapter_name=name)
    sd = load_file(hf_hub_download(repo, "adapter_model.safetensors"))
    sd = {k.removeprefix("base_model.model."): v for k, v in sd.items()}
    result = set_peft_model_state_dict(pipe.unet, sd, adapter_name=name)
    unexpected = getattr(result, "unexpected_keys", None)
    if unexpected:
        raise RuntimeError(f"Adapter {repo}: {len(unexpected)} chaves não reconhecidas, ex.: {unexpected[:3]}")


class Generator:
    """Carrega o pipeline uma vez e reaproveita entre assets (modo batch)."""

    def __init__(self, model_key: str, model_cfg: dict, device: DeviceInfo):
        from diffusers import LCMScheduler, StableDiffusionPipeline

        self.model_key = model_key
        self.cfg = model_cfg
        self.device = device
        t = time.perf_counter()

        kwargs = dict(torch_dtype=device.dtype, safety_checker=None, requires_safety_checker=False)
        if model_cfg.get("fp16_variant", True):
            kwargs["variant"] = "fp16"  # baixa ~2 GB em vez de ~4 GB; em CPU é convertido p/ fp32
        pipe = StableDiffusionPipeline.from_pretrained(model_cfg["base"], **kwargs)

        names, weights = [], []
        for i, lora in enumerate(model_cfg.get("loras") or []):
            name = f"style{i}"
            if lora.get("format") == "peft":
                _load_peft_unet_adapter(pipe, lora["repo"], name)
            else:
                pipe.load_lora_weights(lora["repo"], weight_name=lora.get("weight_name"), adapter_name=name)
            names.append(name)
            weights.append(float(lora.get("scale", 1.0)))
        self.lcm = model_cfg.get("lcm", True)
        if self.lcm:
            pipe.load_lora_weights(LCM_LORA, adapter_name="lcm")
            names.append("lcm")
            weights.append(1.0)
            pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        if names:
            pipe.set_adapters(names, adapter_weights=weights)

        pipe = pipe.to(device.name)
        # Em iGPUs Intel (torch 2.15+xpu), indexação avançada (h[arange, idx]) derruba o driver
        # (UR_RESULT_ERROR_DEVICE_LOST), e o CLIP usa isso no pooled output. O text encoder roda
        # uma vez por prompt e é leve: fica na CPU. UNet e VAE (o trabalho pesado) seguem no XPU.
        self.te_device = "cpu" if device.name == "xpu" else device.name
        if self.te_device != device.name:
            pipe.text_encoder.to("cpu", torch.float32)
        if device.name == "xpu":
            _cpu_add_noise(pipe.scheduler)  # img2img: add_noise também indexa com tensor
        pipe.set_progress_bar_config(disable=True)
        if device.name == "cpu":
            pipe.enable_attention_slicing()
        self.pipe = pipe
        self._img2img = None
        self.load_seconds = time.perf_counter() - t

    @property
    def img2img(self):
        if self._img2img is None:
            from diffusers import StableDiffusionImg2ImgPipeline

            self._img2img = StableDiffusionImg2ImgPipeline.from_pipe(self.pipe)
            self._img2img.set_progress_bar_config(disable=True)
        return self._img2img

    def build_prompt(self, template: str, prompt: str, style: str | None = None) -> str:
        text = template.replace("{prompt}", prompt) if "{prompt}" in template else f"{template} {prompt}"
        parts = [self.cfg.get("trigger"), text, style]
        return ", ".join(p.strip() for p in parts if p and p.strip())

    @contextmanager
    def tileable(self, enabled: bool):
        """Padding circular nas convoluções -> textura que fecha nas bordas (seamless)."""
        if not enabled:
            yield
            return
        convs = [
            m
            for model in (self.pipe.unet, self.pipe.vae)
            for m in model.modules()
            if isinstance(m, torch.nn.Conv2d)
        ]
        old = [m.padding_mode for m in convs]
        for m in convs:
            m.padding_mode = "circular"
        try:
            yield
        finally:
            for m, mode in zip(convs, old):
                m.padding_mode = mode

    def __call__(
        self,
        prompt: str,
        negative: str | None,
        width: int,
        height: int,
        steps: int,
        guidance: float,
        seed: int,
        tileable: bool = False,
        ref: Image.Image | None = None,
        strength: float = 0.6,
    ) -> Image.Image:
        gen = torch.Generator("cpu").manual_seed(seed)
        common = dict(num_inference_steps=steps, guidance_scale=guidance, generator=gen)
        with torch.inference_mode():
            common["prompt_embeds"] = self.encode(prompt)
            if guidance > 1:
                common["negative_prompt_embeds"] = self.encode(negative or "")
        with torch.inference_mode(), self.tileable(tileable):
            if ref is not None:
                ref = ref.convert("RGBA")
                bg = Image.new("RGBA", ref.size, (255, 255, 255, 255))
                init = Image.alpha_composite(bg, ref).convert("RGB")
                init = init.resize((width, height), Image.Resampling.NEAREST)
                # img2img executa só steps*strength passos; garante ao menos 2
                steps_eff = max(steps, int(round(2 / max(strength, 0.05))))
                common["num_inference_steps"] = steps_eff
                with _hide_text_encoder(self.img2img):
                    return self.img2img(image=init, strength=strength, **common).images[0]
            with _hide_text_encoder(self.pipe):
                return self.pipe(width=width, height=height, **common).images[0]

    def encode(self, text: str) -> torch.Tensor:
        """Embeddings do CLIP calculados no dispositivo do text encoder e entregues ao UNet."""
        tok = self.pipe.tokenizer
        ids = tok(text, padding="max_length", max_length=tok.model_max_length, truncation=True,
                  return_tensors="pt").input_ids
        emb = self.pipe.text_encoder(ids.to(self.te_device))[0]
        return emb.to(self.device.name, self.device.dtype)


def _cpu_add_noise(scheduler) -> None:
    """Executa scheduler.add_noise na CPU (alphas_cumprod[timesteps] trava o driver XPU)."""
    orig = scheduler.add_noise

    def add_noise(original_samples, noise, timesteps):
        dev, dt = original_samples.device, original_samples.dtype
        out = orig(original_samples.cpu().float(), noise.cpu().float(), timesteps.cpu())
        return out.to(dev, dt)

    scheduler.add_noise = add_noise


@contextmanager
def _hide_text_encoder(pipe):
    """Com prompt_embeds prontos, o pipeline não precisa do text encoder. Escondê-lo evita
    que o diffusers converta os embeddings para o dtype dele (fp32 na CPU != fp16 no UNet)."""
    te = pipe.text_encoder
    pipe.text_encoder = None
    try:
        yield
    finally:
        pipe.text_encoder = te
