"""Build one AUDIO clip from a native SFX model, an installed adapter, or finished cues."""
import re
from typing import Protocol
import torch.nn.functional as F


class AudioModel(Protocol):
    def generate(self, prompt: str, seed: int, seconds: float, samples: tuple) -> dict: ...
    def release(self) -> None: ...


class StableAudioSFX:
    def __init__(self, model, clip, vae):
        self.model, self.clip, self.vae = model, clip, vae

    def generate(self, prompt, seed, seconds, samples):
        from nodes import common_ksampler
        from comfy_extras.nodes_audio import EmptyLatentAudio, vae_decode_audio
        from _succy_common import unload_only
        if samples:
            raise ValueError("The native SFX text model takes a text prompt. Use the finished clip in Bed or Cue, or connect an adapter that supports samples.")
        try:
            pos = self.clip.encode_from_tokens_scheduled(self.clip.tokenize(prompt))
            neg = self.clip.encode_from_tokens_scheduled(self.clip.tokenize(""))
        finally:
            unload_only(self.clip.patcher)
        # The distilled Small-SFX checkpoint uses the native Stable Audio 3 eight-step path. — Succubus
        empty = EmptyLatentAudio.execute(seconds=seconds, batch_size=1).result[0]
        try:
            sampled = common_ksampler(self.model, seed, 8, 1.0, "lcm", "simple", pos, neg, empty)[0]
        finally:
            unload_only(self.model)
        return vae_decode_audio(self.vae, sampled)

    def release(self):
        from _succy_common import unload_only
        unload_only(self.vae.patcher)


def mix(bed, cue, start):
    if cue is None:
        return bed
    if bed is None and not start:
        return cue
    rate = int((bed or cue)["sample_rate"])
    wet = cue["waveform"]
    if cue["sample_rate"] != rate:
        import comfy.audio
        wet = comfy.audio.resample(wet, cue["sample_rate"], rate)
    at = round(start*rate)
    wet = F.pad(wet, (at,0))
    if bed is None:
        return {"sample_rate":rate, "waveform":wet}
    dry = bed["waveform"]
    dry_channels, wet_channels = dry.shape[-2], wet.shape[-2]
    if min(dry_channels, wet_channels) > 1 and dry_channels != wet_channels:
        channels = max(dry_channels, wet_channels)
        dry = F.pad(dry, (0, 0, 0, channels - dry_channels))
        wet = F.pad(wet, (0, 0, 0, channels - wet_channels))
    length = max(dry.shape[-1], wet.shape[-1])
    return {"sample_rate":rate, "waveform": F.pad(dry,(0,length-dry.shape[-1])) + F.pad(wet.to(dry),(0,length-wet.shape[-1]))}


class Succy_Sound:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"prompt": ("STRING",{"multiline":True}),
                             "seed": ("INT",{"default":0,"min":0,"max":2**63-1}),
                             "seconds": ("FLOAT",{"default":5.0,"min":1.0,"max":1000.0,"step":.1})},
                "optional": {"model": ("MODEL",), "clip": ("CLIP",), "vae": ("VAE",),
                             "adapter": ("SUCCY_AUDIO_MODEL",), "sample": ("AUDIO",),
                             "bed": ("AUDIO",), "cue": ("AUDIO",), "cue_name": ("STRING",{"default":"effect"}),
                             "cue_start": ("FLOAT",{"default":0.0,"min":0.0,"max":86400.0})}}

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "sound"
    CATEGORY = "Succy Pack"
    SUCCY_CACHE = "none"

    def __init__(self):
        self._bed = None

    def sound(self, prompt, seed, seconds, model=None, clip=None, vae=None, adapter=None,
              sample=None, bed=None, cue=None, cue_name="effect", cue_start=0.0):
        alias = "@" + cue_name.lstrip("@")
        missing_cue = cue is None and re.search(r"(?<!\w)" + re.escape(alias) + r"(?![\w-])", prompt, re.I)
        generate_cue = bool(missing_cue and bed is not None)
        prompt = (re.sub(r"(?<!\w)" + re.escape(alias) + r"(?![\w-])", "", prompt, flags=re.I)
                  if cue is not None else prompt)
        if generate_cue or (bed is None and (prompt.strip() or cue is None)):
            if adapter is None and any(x is None for x in (model, clip, vae)):
                raise ValueError("Connect the native MODEL, CLIP and VAE, an audio adapter, or a finished Bed.")
            key = (prompt, int(seed), float(seconds))
            inputs = (model, clip, vae, adapter, sample)
            if self._bed and key == self._bed[0] and all(a is b for a,b in zip(inputs,self._bed[1])):
                generated = self._bed[2]
            else:
                engine = adapter if adapter is not None else StableAudioSFX(model, clip, vae)
                try:
                    rendered = engine.generate(prompt, seed, seconds, (sample,) if sample is not None else ())
                    generated = {"waveform":rendered["waveform"].detach().cpu(), "sample_rate":int(rendered["sample_rate"])}
                finally:
                    engine.release()
                self._bed = (key, inputs, generated)
            if generate_cue:
                cue = generated
            else:
                bed = generated
        out = mix(bed, cue, cue_start)
        return ({"waveform":out["waveform"], "sample_rate":out["sample_rate"]},)

