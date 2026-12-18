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
# SenseNova-Loop (sensenova/SenseNova-Loop-9B): physical layers with a repeated
# middle range (start..end) executed R times and mHC residual streams.
# ==========================================================================
class SenseNovaAdapter(BaseAdapter):
    family = "sensenova"

    def __init__(self, model, tok, path):
        super().__init__(model, tok, path)
        cfg = model.config
        tcfg = cfg.text_config if hasattr(cfg, "text_config") else cfg
        if isinstance(tcfg, dict):
            tcfg = types.SimpleNamespace(**tcfg)
        self.n_layers = int(tcfg.num_hidden_layers)
        self.hidden_size = int(tcfg.hidden_size)
        ls = cfg.loop_settings if hasattr(cfg, "loop_settings") else None
        if isinstance(ls, dict):
            self.loop_start = int(ls["start"])
            self.loop_end = int(ls["end"])
            self.default_R = int(ls.get("eval_count", 1))
        else:
            self.loop_start, self.loop_end, self.default_R = 0, self.n_layers, 1
        self.R = self.default_R
        self.text = model.model.language_model
        self.embed_tokens = self.text.embed_tokens
        self.lm_head = model.lm_head
        self.embed_dtype = self.embed_tokens.weight.dtype
        self._hooks = []
        self._cap = None
        self._hook_outs = {}
        self._patch_visit_cache()
        self._apply_R()

    def _patch_visit_cache(self):
        """Compatibility shim for remote modeling code vs newer transformers cache API."""
        # Newer transformers removed the model-specific output alias used by remote code.
        try:
            import transformers.models.qwen3_5.modeling_qwen3_5 as qmod
            if not hasattr(qmod, "Qwen3_5ModelOutputWithPast"):
                from transformers.modeling_outputs import BaseModelOutputWithPast
                qmod.Qwen3_5ModelOutputWithPast = BaseModelOutputWithPast
        except Exception:
            pass
        mod = sys.modules.get(type(self.text).__module__)
        VC = getattr(mod, "_VisitCache", None) if mod is not None else None
        if VC is None:
            return
        if not hasattr(VC, "get_recurrent_states_to_keep"):
            def _grsk(self, layer_idx=None):
                return self.cache.get_recurrent_states_to_keep(self.virtual)
            VC.get_recurrent_states_to_keep = _grsk
        if not hasattr(VC, "increase_count"):
            def _inc(self, layer_idx=None, state_idx=0):
                return self.cache.increase_count(self.virtual, state_idx)
            VC.increase_count = _inc

    def _apply_R(self):
        R = int(self.R)
        s, e, n = self.loop_start, self.loop_end, self.n_layers
        plan = tuple(range(s)) + tuple(range(s, e)) * R + tuple(range(e, n))
        self.text._loop_plan = plan
        lcc = self.text._loop_cache_config
        lcc.num_hidden_layers = len(plan)
        lcc.layer_types = [self.text.config.layer_types[i] for i in plan]
        try:
            ls = self.model.config.loop_settings
            if isinstance(ls, dict):
                ls["eval_count"] = R
                ls["counts"] = [R]
        except Exception:
            pass

    def set_R(self, R):
        self.R = int(R)
        self._apply_R()

    def embed_ids(self, ids):
        return self.embed_tokens(ids)

    def expected_embedding(self, probs, dtype=None):
        W = self.embed_tokens.weight
        dt = self.embed_dtype if dtype is None else dtype
        return (probs.to(dt) @ W).to(dt)

    def logits_from_readout(self, readout):
        return self.lm_head(readout).float()

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def _install_hooks(self, capture):
        self._remove_hooks()
        self._hook_outs = {}
        layers_map = capture.get("layers_map", {}) if capture else {}
        for key in layers_map:
            # key = ("layer", physical_layer)
            l = key[1]
            layer = self.text.layers[l]

            def hook(mod, inp, out, key=key):
                if self._cap is not None:
                    self._hook_outs.setdefault(key, []).append(out)

            self._hooks.append(layer.register_forward_hook(hook))

    def _call(self, embeds, capture=None, attention_mask=None, cache=None):
        if capture is not None and capture.get("layers_map"):
            self._remove_hooks()
            self._hook_outs = {}
            self._cap = capture
            self._install_hooks(capture)
        else:
            self._cap = None
        kw = dict(inputs_embeds=embeds, attention_mask=attention_mask,
                  past_key_values=cache, use_cache=True,
                  output_hidden_states=True)
        try:
            o = self.text(**kw)
        finally:
            self._cap = None
            if capture is not None and capture.get("layers_map"):
                self._remove_hooks()
        out = {
            "readout": o.last_hidden_state,
            "cache": o.past_key_values,
            "hidden_states": o.hidden_states,
        }
        if capture is not None and capture.get("layers_map"):
            out["hook_outs"] = self._hook_outs
        return out

    def prefill(self, embeds, attention_mask=None, capture=None):
        return self._call(embeds, capture=capture, attention_mask=attention_mask, cache=None)

    def step(self, embed1, cache, pos, capture=None):
        B = embed1.shape[0]
        am = torch.ones((B, int(pos) + 1), dtype=torch.long, device=embed1.device)
        return self._call(embed1, capture=capture, attention_mask=am, cache=cache)


# ==========================================================================
# Inkling-2-Mini (thinkingmachines/Inkling-2-Mini): prelude -> message-passing
# loop block (loop_layer_index_start..end) repeated R times -> coda.
# ==========================================================================
class InklingAdapter(BaseAdapter):
    family = "inkling"

    def __init__(self, model, tok, path):
        super().__init__(model, tok, path)
        cfg = model.config
        tcfg = cfg.text_config if hasattr(cfg, "text_config") else cfg
        self.n_layers = int(tcfg.num_hidden_layers)
        self.hidden_size = int(tcfg.hidden_size)
        self.loop_start = int(tcfg.loop_layer_index_start)
        self.loop_end = int(tcfg.loop_layer_index_end)
        self.default_R = int(getattr(tcfg, "loop_num_passes", 3) or 3)
        self.R = self.default_R
        self.text = model.model.language_model
        self.embed_tokens = self.text.embed_tokens
        self.lm_head = model.lm_head
        self.logit_softcap = model.logit_softcap
        self.embed_dtype = self.embed_tokens.weight.dtype
        self._hooks = []
        self._cap = None
        self._hook_outs = {}
        self._normed_W = None
        self._normed_W_device = None

    def set_R(self, R):
        self.R = int(R)
        try:
            self.text.config.loop_num_passes = self.R
        except Exception:
            pass
        try:
            self.model.config.text_config.loop_num_passes = self.R
        except Exception:
            pass

    def embed_ids(self, ids):
        return self.embed_tokens(ids)

    def _get_normed_W(self):
        if self._normed_W is None or self._normed_W_device != self.embed_tokens.weight.device:
            W = self.embed_tokens.weight
            Wf = W.float()
            eps = float(getattr(self.embed_tokens.embed_norm, "variance_epsilon",
                                getattr(self.embed_tokens.embed_norm, "eps", 1e-6)))
            var = Wf.pow(2).mean(dim=-1, keepdim=True)
            Wn = Wf * torch.rsqrt(var + eps)
            w = getattr(self.embed_tokens.embed_norm, "weight", None)
            if w is not None:
                Wn = Wn * w.float()
            self._normed_W = Wn.contiguous()
            self._normed_W_device = W.device
        return self._normed_W

    def expected_embedding(self, probs, dtype=None):
        Wn = self._get_normed_W()
        n = int(probs.shape[-1])
        if n < Wn.shape[0]:
            Wn = Wn[:n]
        dt = self.embed_dtype if dtype is None else dtype
        return (probs.float() @ Wn).to(dt)

    def logits_from_readout(self, readout):
        return self.logit_softcap(self.lm_head(readout).float())

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def _install_hooks(self, capture):
        self._remove_hooks()
        self._hook_outs = {}
        layers_map = capture.get("layers_map", {}) if capture else {}
        for key in layers_map:
            l = key[1]
            layer = self.text.layers[l]

            def hook(mod, inp, out, key=key):
                if self._cap is not None:
                    self._hook_outs.setdefault(key, []).append(out)

            self._hooks.append(layer.register_forward_hook(hook))

    def _call(self, embeds, capture=None, attention_mask=None, cache=None):
        if capture is not None and capture.get("layers_map"):
            self._install_hooks(capture)
            self._cap = capture
        else:
            self._cap = None
        kw = dict(inputs_embeds=embeds, use_cache=True, cache=cache)
        if attention_mask is not None:
            kw["attention_mask"] = attention_mask
        try:
            o = self.text(**kw)
        finally:
            self._cap = None
            if capture is not None and capture.get("layers_map"):
                self._remove_hooks()
        out = {
            "readout": o.last_hidden_state,
            "cache": getattr(o, "cache", None) if getattr(o, "cache", None) is not None
            else getattr(o, "past_key_values", None),
        }
        if capture is not None and capture.get("layers_map"):
            out["hook_outs"] = self._hook_outs
        return out

    def prefill(self, embeds, attention_mask=None, capture=None):
        return self._call(embeds, capture=capture, attention_mask=attention_mask, cache=None)

    def step(self, embed1, cache, pos, capture=None):
        return self._call(embed1, capture=capture, attention_mask=None, cache=cache)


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
