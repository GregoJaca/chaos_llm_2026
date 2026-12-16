"""Model-family adapters for looped language models.

Each adapter exposes a uniform incremental inference interface and records
hidden states along the within-token loop axis (passes) and along the layer
axis inside a pass.
"""
from __future__ import annotations

import os
import sys
import types

import torch

try:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
except Exception:  # pragma: no cover
    AutoConfig = AutoModelForCausalLM = AutoTokenizer = None


def detect_family(path: str) -> str:
    p = os.path.expanduser(path).lower()
    if "ouro" in p:
        return "ouro"
    if "huginn" in p:
        return "huginn"
    if "sensenova" in p:
        return "sensenova"
    if "inkling" in p:
        return "inkling"
    # fallback: inspect config
    try:
        import json
        cfg = json.load(open(os.path.join(os.path.expanduser(path), "config.json")))
        mt = str(cfg.get("model_type", ""))
        if "ouro" in mt:
            return "ouro"
        if "sensenova" in mt:
            return "sensenova"
        if "inkling" in mt:
            return "inkling"
        if "raven" in mt or "recurrent" in mt:
            return "huginn"
    except Exception:
        pass
    raise ValueError(f"cannot detect family for {path}")


def _pick_layers(n_layers, n_probe=5):
    if n_probe >= n_layers:
        return list(range(n_layers))
    if n_probe == 1:
        return [n_layers - 1]
    idx = sorted(set(int(round(i * (n_layers - 1) / (n_probe - 1))) for i in range(n_probe)))
    return idx


class BaseAdapter:
    family = "base"
    n_layers = 0
    hidden_size = 0
    default_R = 1
    embed_dtype = torch.bfloat16
    tied = False
    has_softcap = False
    softcap = None

    def __init__(self, model, tok, path):
        self.model = model.eval()
        self.tok = tok
        self.path = path

    # --- loop count -------------------------------------------------------
    def get_R(self):
        return self.R

    def set_R(self, R):
        self.R = int(R)

    # --- embeddings -------------------------------------------------------
    def embed_ids(self, ids):
        """ids [B, L] long -> input embeddings fed to the first layer."""
        raise NotImplementedError

    def expected_embedding(self, probs, dtype=None):
        """probs [B, V] float32 -> expected embedding [B, D] in embed dtype."""
        raise NotImplementedError

    # --- inference --------------------------------------------------------
    def _prep_hooks(self, probe_layers):
        raise NotImplementedError

    def prefill(self, embeds, attention_mask=None, capture=None):
        raise NotImplementedError

    def step(self, embed1, cache, pos, capture=None):
        raise NotImplementedError

    def logits_from_readout(self, readout):
        raise NotImplementedError


# ==========================================================================
# Ouro (ByteDance/Ouro-1.4B, Ouro-2.6B): whole shared stack repeated R times
# ==========================================================================
class OuroAdapter(BaseAdapter):
    family = "ouro"

    def __init__(self, model, tok, path):
        super().__init__(model, tok, path)
        cfg = model.config
        self.n_layers = int(cfg.num_hidden_layers)
        self.hidden_size = int(cfg.hidden_size)
        self.default_R = int(getattr(cfg, "total_ut_steps", 4) or 4)
        self.R = self.default_R
        self.embed_dtype = model.get_input_embeddings().weight.dtype
        self.lm_head = model.lm_head
        self._hooks = []
        self._cap = None
        self._hook_outs = {}

    def set_R(self, R):
        self.R = int(R)
        self.model.config.total_ut_steps = self.R
        self.model.model.total_ut_steps = self.R

    def embed_ids(self, ids):
        return self.model.get_input_embeddings()(ids)

    def expected_embedding(self, probs, dtype=None):
        W = self.model.get_input_embeddings().weight
        dt = self.embed_dtype if dtype is None else dtype
        return (probs.to(dt) @ W).to(dt)

    def logits_from_readout(self, readout):
        return self.lm_head(readout).float()

    def _install_hooks(self, probe_layers):
        self._remove_hooks()
        self._hook_outs = {}
        for l in probe_layers:
            layer = self.model.model.layers[l]

            def hook(mod, inp, out, l=l):
                if self._cap is not None:
                    self._hook_outs.setdefault(l, []).append(out)

            self._hooks.append(layer.register_forward_hook(hook))

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def _call(self, capture, probe_layers, **kw):
        """Run model.model and optionally capture per-pass outputs of probe layers."""
        if capture is not None:
            # capture: dict(layers=[...]) ; hooks are installed for these layers
            self._install_hooks(probe_layers)
            self._hook_outs = {}
            self._cap = capture
        try:
            o, hlist, glist = self.model.model(**kw)
        finally:
            self._cap = None
            if capture is not None:
                self._remove_hooks()
        out = {
            "readout": hlist[-1],           # [B, seq, D] post-norm, last pass
            "pass_states": hlist,            # list len R of [B, seq, D] post-norm
            "gates": glist,                  # list len R of [B, seq, 1]
            "cache": o.past_key_values,
        }
        if capture is not None:
            # layers: dict l -> list len R of [B, seq, D]
            out["layers"] = self._hook_outs
        return out

    def prefill(self, embeds, attention_mask=None, capture=None):
        probe_layers = capture["layers"] if capture else []
        return self._call(capture, probe_layers, inputs_embeds=embeds,
                          attention_mask=attention_mask, use_cache=True)

    def step(self, embed1, cache, pos, capture=None):
        probe_layers = capture["layers"] if capture else []
        pos_t = torch.as_tensor([int(pos)], dtype=torch.long, device=embed1.device)
        return self._call(capture, probe_layers, inputs_embeds=embed1,
                          past_key_values=cache, use_cache=True, cache_position=pos_t)


# ==========================================================================
# Huginn (tomg-group-umd/huginn-0125): prelude -> recurrent core R times -> coda
# ==========================================================================
class HuginnAdapter(BaseAdapter):
    family = "huginn"

    def __init__(self, model, tok, path):
        super().__init__(model, tok, path)
        cfg = model.config
        self.n_layers = int(cfg.n_layers_in_prelude + cfg.n_layers_in_recurrent_block + cfg.n_layers_in_coda)
        self.hidden_size = int(cfg.n_embd)
        self.default_R = int(getattr(cfg, "mean_recurrence", 32))
        self.R = self.default_R
        self.embed_dtype = model.transformer.wte.weight.dtype
        self.lm_head = model.lm_head
        self.n_pre = int(cfg.n_layers_in_prelude)
        self.n_core = int(cfg.n_layers_in_recurrent_block)
        self.n_coda = int(cfg.n_layers_in_coda)
        self.ln_f = model.transformer.ln_f
        try:
            self.emb_scale = float(model.emb_scale)
        except Exception:
            self.emb_scale = 1.0
        self._hooks = []
        self._cap = None
        self._hook_outs = {}

    def get_R(self):
        return self.R

    def set_R(self, R):
        self.R = int(R)

    def embed_ids(self, ids):
        """Layer-0 input embedding: raw wte lookup times configured emb_scale."""
        return self.model.transformer.wte(ids) * self.emb_scale

    def expected_embedding(self, probs, dtype=None):
        W = self.model.transformer.wte.weight
        dt = self.embed_dtype if dtype is None else dtype
        return ((probs.to(dt) @ W) * self.emb_scale).to(dt)

    def logits_from_readout(self, readout):
        return self.lm_head(readout).float()

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def _install_hooks(self, capture):
        """Capture:
        - core_last: output of last core block for each recurrent iteration (len R)
        - layers: for layer indices in capture['layers'] (full physical index list:
          prelude layers 0..n_pre-1, core layers, coda layers) capture output list.
        """
        self._remove_hooks()
        self._hook_outs = {}
        tr = self.model.transformer
        if capture.get("core_last", False):
            layer = tr.core_block[-1]

            def hook(mod, inp, out, key="core_last"):
                if self._cap is not None:
                    self._hook_outs.setdefault(key, []).append(out)

            self._hooks.append(layer.register_forward_hook(hook))
        # optional specific layer captures
        for key in capture.get("layers_map", {}):
            modname, idx = key  # ("prelude"|"core_block"|"coda", index)
            seqmap = {"prelude": tr.prelude, "core_block": tr.core_block, "coda": tr.coda}
            mod = seqmap[modname][idx]

            def hook(mod, inp, out, key=key):
                if self._cap is not None:
                    self._hook_outs.setdefault(key, []).append(out)

            self._hooks.append(mod.register_forward_hook(hook))

    def _call(self, capture, **kw):
        if capture is not None:
            self._remove_hooks()
            self._hook_outs = {}
            self._cap = capture
            self._install_hooks(capture)
        try:
            o = self.model(**kw)
        finally:
            self._cap = None
            if capture is not None:
                self._remove_hooks()
        out = {
            "readout": o.hidden_states,      # [B, seq, D] after ln_f (requires return_head)
            "latent": o.latent_states,       # [B, seq, D] latent before coda (after ln_f inside iterate)
            "cache": o.past_key_values,
            "logits": o.logits,
        }
        if capture is not None:
            out["hook_outs"] = self._hook_outs
        return out

    def prefill(self, embeds, attention_mask=None, capture=None, init_states=None):
        # Huginn forward requires input_ids (used for shape and compile_mask); pass dummy ids
        B, L = embeds.shape[0], embeds.shape[1]
        ids = torch.zeros((B, L), dtype=torch.long, device=embeds.device)
        kw = dict(input_ids=ids, input_embeds=embeds / self.emb_scale, use_cache=True, num_steps=self.R,
                  output_details={"return_logits": True, "return_latents": True,
                                  "return_head": True, "return_stats": False})
        if init_states is not None:
            kw["input_states"] = init_states
        else:
            kw["init_scale"] = 0.0
        return self._call(capture, **kw)

    def step(self, embed1, cache, pos, capture=None, init_states=None):
        B = embed1.shape[0]
        ids = torch.zeros((B, 1), dtype=torch.long, device=embed1.device)
        kw = dict(input_ids=ids, input_embeds=embed1 / self.emb_scale, past_key_values=cache, use_cache=True,
                  num_steps=self.R, position_ids=torch.tensor([[int(pos)]], dtype=torch.long,
                                                               device=embed1.device),
                  output_details={"return_logits": True, "return_latents": True,
                                  "return_head": True, "return_stats": False})
        if init_states is not None:
            kw["input_states"] = init_states
        else:
            kw["init_scale"] = 0.0
        return self._call(capture, **kw)
