"""End-to-end Ming-3.0-tts-tiny inference engine on VulkanTorch (multi-stream shareable)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import vulkantorch as vt

from .audio_vae import AudioVAEDecoderRunner, AudioVAEEncoderRunner
from .backbone import BailingMoeV3Runner
from .flow import AggregatorRunner, FlowDiTRunner
from .prompt import MingPromptBuilder, resolve_task
from .speaker import CampPlusExtractor, CampPlusVulkanRunner, load_audio_mono, save_wav


_GGUF_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _read_gguf_kv_strings(path: Path, keys: Set[str]) -> Dict[str, str]:
    """Read selected UTF-8 string metadata entries from a GGUF v2/v3 header (< 1 ms, zero deps)."""
    found: Dict[str, str] = {}

    def _read_str(f) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8")

    def _skip_val(f, vtype: int) -> None:
        if vtype == 8:  # STRING
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(n, 1)
        elif vtype == 9:  # ARRAY
            et, cnt = struct.unpack("<IQ", f.read(12))
            if et in _GGUF_SCALAR_SIZES:
                f.seek(_GGUF_SCALAR_SIZES[et] * cnt, 1)
            else:
                for _ in range(cnt):
                    _skip_val(f, et)
        elif vtype in _GGUF_SCALAR_SIZES:
            f.seek(_GGUF_SCALAR_SIZES[vtype], 1)
        else:
            raise ValueError(f"Unsupported GGUF metadata type {vtype}")

    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            return found
        _ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            k = _read_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            if k in keys and vtype == 8:
                found[k] = _read_str(f)
                if len(found) == len(keys):
                    break
            else:
                _skip_val(f, vtype)
    return found


@dataclass
class SynthesisResult:
    waveform: np.ndarray            # 1D float32, 44.1 kHz
    sample_rate: int
    latents: np.ndarray             # [N, 64] float32
    stop_probs: List[float]
    stopped: bool
    prompt_tokens: int
    prompt_latent_steps: int
    timings_ms: Dict[str, float]


class MingTinyTTS:
    """Complete Ming-3.0-tts-tiny runner on VulkanTorch.

    Loads all read-only weights once into GPU VRAM from a single GGUF file.
    Call :meth:`fork` with a ``vt.Stream`` to spawn concurrent worker instances
    that share 100% of GPU weights with zero VRAM duplication (~100 MB per worker).
    """

    def __init__(
        self,
        gguf_path: str | Path,
        model_dir: Optional[str | Path] = None,
        *,
        exec_ctx=None,
        max_ctx: int = 1024,
        load_encoder: bool = True,
        _shared: Optional[dict] = None,
    ):
        self.gguf_path = Path(gguf_path)
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.max_ctx = int(max_ctx)

        if _shared is None:
            self.rt = exec_ctx if exec_ctx is not None else vt.Runtime()
            self.exec_ctx = self.rt
            self.gpu = self.exec_ctx.gpu()

            t0 = time.perf_counter()
            meta = _read_gguf_kv_strings(self.gguf_path, {"ming3_tts.config_json", "ming3_tts.tokenizer_json"})
            if "ming3_tts.config_json" in meta:
                self.cfg = json.loads(meta["ming3_tts.config_json"])
            elif self.model_dir is not None and (self.model_dir / "config.json").is_file():
                self.cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
            else:
                raise FileNotFoundError(
                    f"GGUF {self.gguf_path} has no embedded ming3_tts.config_json; pass --model-dir with config.json."
                )

            self.sample_rate = int(self.cfg["tts_config"]["sample_rate"])  # 44100
            self.pad_align_samples = int(self.cfg["audio_config"]["enc_kwargs"]["hop_size"]) * int(
                self.cfg["audio_config"]["patch_size"]
            )  # 3528

            self._gf = vt.GgufFile(str(self.gguf_path), self.gpu, 512 << 20)
            all_names = self._gf.names()

            self._bb_w = {
                k: self._gf.tensor(k)
                for k in all_names
                if k.startswith("model.") or k.startswith("stop_head.") or k.startswith("spk_head.")
            }
            self._flow_w = {k: self._gf.tensor(k) for k in all_names if k.startswith("flowloss.")}
            self._agg_w = {k: self._gf.tensor(k) for k in all_names if k.startswith("linear_proj_audio.")}
            self._dec_w = {k: self._gf.tensor(k) for k in all_names if k.startswith("audio.decoder.")}
            self._enc_w = (
                {k: self._gf.tensor(k) for k in all_names if k.startswith("audio.encoder.")}
                if load_encoder
                else {}
            )
            self._camp_w = {k: self._gf.tensor(k) for k in all_names if k.startswith("campplus.")}
            self._istft_win = np.frombuffer(
                self._dec_w["audio.decoder.head.istft.window"].to_bytes(), dtype=np.float32
            ).copy()

            if "ming3_tts.tokenizer_json" in meta:
                self.prompt_builder = MingPromptBuilder(meta["ming3_tts.tokenizer_json"], self.cfg["tts_config"])
            elif self.model_dir is not None and (self.model_dir / "tokenizer.json").is_file():
                self.prompt_builder = MingPromptBuilder(self.model_dir / "tokenizer.json", self.cfg["tts_config"])
            else:
                raise FileNotFoundError(
                    f"GGUF {self.gguf_path} has no embedded ming3_tts.tokenizer_json; pass --model-dir with tokenizer.json."
                )

            if self._camp_w:
                self.campplus = CampPlusVulkanRunner(self.exec_ctx, self._camp_w)
            elif self.model_dir is not None and (self.model_dir / "campplus.onnx").is_file():
                self.campplus = CampPlusExtractor(self.model_dir / "campplus.onnx")
            else:
                raise FileNotFoundError(
                    f"GGUF {self.gguf_path} has no embedded campplus.* weights; pass --model-dir with campplus.onnx."
                )

            self.backbone = BailingMoeV3Runner(self.exec_ctx, self._bb_w, self.cfg["llm_config"], max_ctx=self.max_ctx)
            self.flow = FlowDiTRunner(
                self.exec_ctx, self._flow_w, self.cfg["flow_config"], llm_hidden_size=self.backbone.hidden_size
            )
            self.aggregator = AggregatorRunner(self.exec_ctx, self._agg_w, self.cfg["aggregator_config"])
            self.decoder = AudioVAEDecoderRunner(self.exec_ctx, self._dec_w, self.cfg["audio_config"], self._istft_win)
            self.encoder = (
                AudioVAEEncoderRunner(self.exec_ctx, self._enc_w, self.cfg["audio_config"])
                if self._enc_w
                else None
            )
            self.load_seconds = time.perf_counter() - t0
        else:
            # Forked stream sharing 100% of read-only GPU weights, tokenizer, and campplus
            self.rt = _shared["rt"]
            self.exec_ctx = exec_ctx
            self.gpu = exec_ctx.gpu()
            self.cfg = _shared["cfg"]
            self.sample_rate = _shared["sample_rate"]
            self.pad_align_samples = _shared["pad_align_samples"]
            self._gf = _shared["gf"]
            self._bb_w = _shared["bb_w"]
            self._flow_w = _shared["flow_w"]
            self._agg_w = _shared["agg_w"]
            self._dec_w = _shared["dec_w"]
            self._enc_w = _shared["enc_w"]
            self._camp_w = _shared["camp_w"]
            self._istft_win = _shared["istft_win"]
            self.prompt_builder = _shared["prompt_builder"]
            shared_camp = _shared["campplus"]
            self.campplus = shared_camp.fork(exec_ctx) if isinstance(shared_camp, CampPlusVulkanRunner) else shared_camp

            self.backbone = _shared["backbone"].fork(exec_ctx)
            self.flow = FlowDiTRunner(
                exec_ctx, self._flow_w, self.cfg["flow_config"], llm_hidden_size=self.backbone.hidden_size
            )
            self.aggregator = AggregatorRunner(exec_ctx, self._agg_w, self.cfg["aggregator_config"])
            self.decoder = AudioVAEDecoderRunner(exec_ctx, self._dec_w, self.cfg["audio_config"], self._istft_win)
            self.encoder = (
                AudioVAEEncoderRunner(exec_ctx, self._enc_w, self.cfg["audio_config"])
                if self._enc_w
                else None
            )
            self.load_seconds = 0.0

    def fork(self, stream: Optional[vt.Stream] = None) -> "MingTinyTTS":
        """Spawn a concurrent worker sharing all GPU weights on a separate ``vt.Stream``."""
        s = stream if stream is not None else self.rt.create_stream()
        return MingTinyTTS(
            self.gguf_path,
            self.model_dir,
            exec_ctx=s,
            max_ctx=self.max_ctx,
            _shared={
                "rt": self.rt,
                "cfg": self.cfg,
                "sample_rate": self.sample_rate,
                "pad_align_samples": self.pad_align_samples,
                "gf": self._gf,
                "bb_w": self._bb_w,
                "flow_w": self._flow_w,
                "agg_w": self._agg_w,
                "dec_w": self._dec_w,
                "enc_w": self._enc_w,
                "camp_w": self._camp_w,
                "istft_win": self._istft_win,
                "prompt_builder": self.prompt_builder,
                "campplus": self.campplus,
                "backbone": self.backbone,
            },
        )

    def _ensure_encoder(self) -> AudioVAEEncoderRunner:
        if self.encoder is None:
            self._enc_w = {k: self._gf.tensor(k) for k in self._gf.names() if k.startswith("audio.encoder.")}
            self.encoder = AudioVAEEncoderRunner(self.exec_ctx, self._enc_w, self.cfg["audio_config"])
        return self.encoder

    def _load_aligned_prompt_wav(self, wavs: str | Tuple[str, ...]) -> np.ndarray:
        if isinstance(wavs, str):
            w = load_audio_mono(wavs, self.sample_rate)
        else:
            w = np.concatenate([load_audio_mono(p, self.sample_rate) for p in wavs], axis=0)
        rem = len(w) % self.pad_align_samples
        if rem:
            w = np.pad(w, (0, self.pad_align_samples - rem), mode="constant")
        return w

    def generate(
        self,
        *,
        task: str = "seed",
        text: str,
        prompt_wav: Optional[str | Sequence[str]] = None,
        prompt_text: Optional[str | Sequence[str]] = None,
        target_language: Optional[str] = None,
        instruction: Optional[str] = None,
        dialect: Optional[str] = None,
        emotion: Optional[str] = None,
        style: Optional[str] = None,
        speed: Optional[str] = None,
        pitch: Optional[str] = None,
        volume: Optional[str] = None,
        ip: Optional[str] = None,
        seed: int = 1234,
        cfg_scale: float = 2.0,
        flow_steps: int = 10,
        sigma: float = 0.25,
        temperature: float = 0.0,
        min_decode_steps: Optional[int] = None,
        max_decode_steps: Optional[int] = None,
        stop_threshold: Optional[float] = None,
        output_path: Optional[str | Path] = None,
    ) -> SynthesisResult:
        t_total0 = time.perf_counter()
        req = resolve_task(
            task,
            text=text,
            prompt_wav=prompt_wav,
            prompt_text=prompt_text,
            target_language=target_language,
            instruction=instruction,
            dialect=dialect,
            emotion=emotion,
            style=style,
            speed=speed,
            pitch=pitch,
            volume=volume,
            ip=ip,
        )

        tts_cfg = self.cfg["tts_config"]
        min_steps = int(tts_cfg["minimum_decode_steps"]) if min_decode_steps is None else int(min_decode_steps)
        max_steps = int(tts_cfg["maximum_decode_steps"]) if max_decode_steps is None else int(max_decode_steps)
        stop_th = float(tts_cfg["stop_threshold"]) if stop_threshold is None else float(stop_threshold)

        rng = np.random.default_rng(int(seed))

        # 1. Speaker embedding (CAM++) & optional AudioVAE prompt latent encoding
        t_cond0 = time.perf_counter()
        spk_hidden: Optional[np.ndarray] = None
        if req.conditioning == "multi_speaker":
            assert isinstance(req.prompt_wav, tuple)
            spk_embs = np.concatenate([self.campplus.extract(p) for p in req.prompt_wav], axis=0)
            spk_hidden = self.backbone.project_speaker(spk_embs)
        elif req.conditioning in ("prompt_latent", "speaker_only"):
            assert isinstance(req.prompt_wav, str)
            spk_emb = self.campplus.extract(req.prompt_wav)
            spk_hidden = self.backbone.project_speaker(spk_emb)

        prompt_latent: Optional[np.ndarray] = None
        prompt_hidden: Optional[np.ndarray] = None
        prompt_latent_steps = 0
        if req.conditioning in ("prompt_latent", "multi_speaker"):
            assert req.prompt_wav is not None
            enc = self._ensure_encoder()
            wav_44k = self._load_aligned_prompt_wav(req.prompt_wav)
            prompt_latent = enc.encode_latent(wav_44k, rng=rng)  # [N, 64]
            prompt_latent_steps = int(prompt_latent.shape[0])
            prompt_hidden = self.aggregator.run_batch(prompt_latent[:, None, :])[:, 0, :]  # [N, 1536]
        t_cond_ms = (time.perf_counter() - t_cond0) * 1000.0

        # 2. Build token IDs & assemble inputs_embeds
        token_ids, spk_positions = self.prompt_builder.build(
            req, prompt_latent_tokens=prompt_latent_steps, assistant_instruction=True
        )
        embeds = self.backbone.embed_tokens(np.array(token_ids, dtype=np.int32))  # [T_prompt, 1536]
        if prompt_hidden is not None:
            embeds[-prompt_latent_steps:, :] = prompt_hidden
        if req.conditioning == "masked_speaker":
            for p_idx in spk_positions:
                embeds[p_idx, :] = 0.0
        elif spk_hidden is not None:
            for row_i, p_idx in enumerate(spk_positions):
                embeds[p_idx, :] = spk_hidden[row_i]

        # 3. Backbone Prefill
        t_pre0 = time.perf_counter()
        hidden, stop_logits = self.backbone.prefill(embeds)
        t_pre_ms = (time.perf_counter() - t_pre0) * 1000.0

        # 4. Autoregressive loop (old_shift: predict Flow latent BEFORE stop check on hidden)
        latent_history = (
            prompt_latent[-1:].reshape(1, 1, 64).astype(np.float32)
            if prompt_latent is not None
            else np.zeros((1, 1, 64), dtype=np.float32)
        )
        generated: List[np.ndarray] = []
        stop_probs: List[float] = []
        stopped = False
        cur_pos = len(token_ids)

        t_bb_dec = 0.0
        t_flow = 0.0
        t_agg = 0.0

        for step in range(max_steps):
            # Sample next 64-d audio latent (80 ms) via Flow-Matching DiT
            tf0 = time.perf_counter()
            sampled = self.flow.sample(
                hidden.reshape(1, 1, -1),
                latent_history,
                steps=flow_steps,
                cfg_scale=cfg_scale,
                sigma=sigma,
                temperature=temperature,
                rng=rng,
            )  # [1, 1, 64]
            t_flow += time.perf_counter() - tf0
            generated.append(sampled[0])  # [1, 64]

            # old_shift stop check (applied to the same hidden that produced this latent)
            sl = stop_logits[0].astype(np.float64)
            sl -= np.max(sl)
            sp = float(np.exp(sl[1]) / (np.exp(sl[0]) + np.exp(sl[1])))
            stop_probs.append(sp)
            if (step + 1) >= min_steps and sp > stop_th:
                stopped = True
                break
            if (step + 1) >= max_steps or cur_pos >= self.max_ctx:
                break

            # Project sampled latent back to LLM space via Aggregator (8L DiT)
            ta0 = time.perf_counter()
            next_emb = self.aggregator.run_single(sampled)  # [1, 1, 1536]
            t_agg += time.perf_counter() - ta0

            latent_history = sampled

            # Next AR backbone step (static graph replay!)
            tb0 = time.perf_counter()
            hidden, stop_logits = self.backbone.decode_step(next_emb[0], position=cur_pos)
            t_bb_dec += time.perf_counter() - tb0
            cur_pos += 1

        latents = np.concatenate(generated, axis=0)  # [N, 64]

        # 5. Decode 12.5 Hz latents -> 44.1 kHz waveform via AudioVAE
        t_vae0 = time.perf_counter()
        waveform = self.decoder.decode(latents)
        t_vae_ms = (time.perf_counter() - t_vae0) * 1000.0
        t_total_ms = (time.perf_counter() - t_total0) * 1000.0

        if output_path is not None:
            save_wav(output_path, waveform, self.sample_rate)

        return SynthesisResult(
            waveform=waveform,
            sample_rate=self.sample_rate,
            latents=latents,
            stop_probs=stop_probs,
            stopped=stopped,
            prompt_tokens=len(token_ids),
            prompt_latent_steps=prompt_latent_steps,
            timings_ms={
                "cond_enc": t_cond_ms,
                "prefill": t_pre_ms,
                "backbone_decode": t_bb_dec * 1000.0,
                "flow_dit": t_flow * 1000.0,
                "aggregator": t_agg * 1000.0,
                "audio_vae_dec": t_vae_ms,
                "total": t_total_ms,
            },
        )
