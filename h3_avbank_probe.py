# -*- coding: utf-8 -*-
"""Make ref2va reference rows coexist with keyframe anchors in one generation.

Comfy's PackedLayout ALREADY composes both - keyframe cond rows pack right
after text, ref rows after them, one shared row cursor
(comfy/ldm/minimax/model.py:297). The refs+keyframes crash is a plumbing bug
in MiniMaxH3.extra_conds (comfy/model_base.py:2098): when both keys are
present, the refs branch OVERWRITES payload["cond_video_latents"] instead of
appending, so the packed sequence has more cond rows than latents. This module
monkey-patches extra_conds to MERGE (keyframes first, matching the layout's
segment order), and adds H3KeyframeInject.

OWNERSHIP - this site was shared with ComfyUI-H3-Motion-Context up to its
0.3.1. That pack's patch_payload.py wrapped the same method for the same
reason and REFUSED to stack on an unrecognised wrapper: if we got here first,
their pack errored out and continuity=context_pin died (user-reported,
2026-08-11). Their detection honoured a shared marker ABI - a wrapper
carrying `_h3_motion_context_payload_patch = True` is recognised as a
compatible copy and they stand down. So this wrapper:

  1. does everything their wrapper did (video merge + audio latents +
     frame_count passthrough, for ANY keyframes+refs graph - theirs only
     fired on payloads carrying their marker keys), and
  2. declares the marker, so with a 0.3.x-era Motion-Context (or a fork
     vendoring its patch) whichever pack loads first owns the site and the
     other stands down cleanly. Load order stops mattering.

Motion-Context 0.4.0+ no longer patches this method at all - ComfyUI 0.34+
composes keyframes and references natively - but the marker stays declared:
a mixed install (0.3.x-era fork here, 0.4+ there) still has to coexist.

THE KEYFRAME-AUDIO RULE: Motion-Context 0.4+ carries its pinned audio as a
KEYFRAME with its own audio_latent (fractional, negative index), and a
Ref2VA chain has refs on the same conditioning, so this wrapper runs on
those graphs. The 2.7.2 body rebuilt cond_audio_latents from refs only,
which dropped the audio-keyframe rows the layout had already allocated -
reproduced as "shape mismatch [882, 32] vs [956, 32]" at the shot-2
boundary after shot 1 fully rendered. Since ComfyUI 0.34.0 the core itself
builds these lists (MiniMaxH3._cond_latents, keyframes then references,
keyframe audio included); whenever that helper exists we delegate to it, so
the override can never disagree with the row arithmetic that made the rows.
On older cores the local rebuild stands, extended to keyframe audio too -
a no-op there, because nothing on the old layout gives a keyframe audio.
"""

import comfy.model_base as _mb
import node_helpers

# ComfyUI-H3-Motion-Context's shared ABI (patch_payload.py). Declaring the
# marker promises our wrapper subsumes theirs - keep the body a superset.
_MC_MARKER = "_h3_motion_context_payload_patch"


def _apply_merge_patch():
    cur = _mb.MiniMaxH3.extra_conds
    if getattr(cur, "_h3_avbank_merge", False):
        return
    if getattr(cur, _MC_MARKER, False):
        # Motion-Context (or a pack vendoring its patch) got here first and
        # its wrapper handles the same collision - stand down.
        print("[H3AVBank] extra_conds already owned by a Motion-Context-"
              "compatible patch - standing down.", flush=True)
        return
    _orig = cur

    def extra_conds(self, **kwargs):
        out = _orig(self, **kwargs)
        kf = kwargs.get("minimax_keyframes")
        refs = kwargs.get("minimax_refs")
        if not kf or not refs:
            return out           # one mechanism in play - stock is correct
        cond = out.get("minimax_payload")
        payload = getattr(cond, "cond", None) if cond is not None else None
        if not isinstance(payload, dict):
            print("[H3AVBank] could not reach the H3 payload - keyframe "
                  "latents may be overwritten by refs", flush=True)
            return out
        # layout packs keyframe cond rows FIRST, then ref rows - the latent
        # list must match that order. ComfyUI 0.34+ already composed exactly
        # these lists for the rows it built (see the keyframe-audio rule in
        # the module docstring): delegate to the same helper so our override
        # is the core's own arithmetic, never a re-derivation of it.
        _cl = getattr(self, "_cond_latents", None)
        if callable(_cl):
            payload.update(_cl(kf, refs))
            return out
        payload["cond_video_latents"] = (
            [k["latent"] for k in kf if "latent" in k]
            + [r["latent"] for r in refs if "latent" in r])
        # audio reference latents ride the same payload (Motion-Context's
        # timeline audio ref depends on this; harmless when absent).
        # Keyframe audio first, mirroring the layout's row order - on the
        # old layout (the only core that reaches this branch) keyframes
        # carry audio in practice never, so this matches the pre-0.4 list.
        aud = ([k["audio_latent"] for k in kf
                if k.get("audio_latent") is not None]
               + [r["audio_latent"] for r in refs
                  if r.get("audio_latent") is not None])
        if aud:
            payload["cond_audio_latents"] = aud
        # frame_count only when the graph supplied one - overwriting a value
        # the original already set with None breaks the last-frame anchor
        fc = kwargs.get("minimax_frame_count")
        if fc is not None:
            payload["frame_count"] = fc
        return out

    extra_conds._h3_avbank_merge = True
    setattr(extra_conds, _MC_MARKER, True)
    _mb.MiniMaxH3.extra_conds = extra_conds
    print("[H3AVBank] extra_conds merge patch active (refs + keyframes "
          "compose; Motion-Context-compatible)", flush=True)


_apply_merge_patch()


class H3KeyframeInject:
    """Add a frame-0 start keyframe to existing conditioning (ref2va etc.).

    The keyframe is what the video PHYSICALLY continues from; the refs on
    the incoming conditioning stay what the encoder looks at for identity.
    Requires the extra_conds merge patch in this module (applied at import).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "conditioning": ("CONDITIONING",),
            "vae": ("VAE",),
            "start_image": ("IMAGE",),
            "width": ("INT", {"default": 544, "min": 32, "max": 4096, "step": 32}),
            "height": ("INT", {"default": 960, "min": 32, "max": 4096, "step": 32}),
            "length": ("INT", {"default": 362, "min": 5, "max": 3600, "step": 17,
                "tooltip": "Must match the generation's frame count."}),
        }, "optional": {
            "end_image": ("IMAGE", {"tooltip": "Optional last-frame anchor."}),
        }}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "inject"
    CATEGORY = "model/conditioning/minimax"

    def inject(self, conditioning, vae, start_image, width, height, length,
               end_image=None):
        from comfy_extras.nodes_minimax_h3 import _resize, align_frame_count
        frame_count = align_frame_count(max(5, length))
        keyframes = [{"resolved_frame_index": 0,
                      "latent": vae.encode(_resize(start_image[:1], width, height, "disabled"))}]
        if end_image is not None:
            keyframes.append({"resolved_frame_index": frame_count - 1,
                              "latent": vae.encode(_resize(end_image[:1], width, height, "center"))})
        out = node_helpers.conditioning_set_values(conditioning, {
            "minimax_keyframes": keyframes,
            "minimax_frame_count": frame_count,
        })
        print(f"[H3AVBank] injected {len(keyframes)} keyframe(s) at "
              f"{[k['resolved_frame_index'] for k in keyframes]} "
              f"(frame_count {frame_count})", flush=True)
        return (out,)


NODE_CLASS_MAPPINGS = {"H3KeyframeInject": H3KeyframeInject}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3KeyframeInject": "H3 Keyframe Inject (experimental: refs + start frame)"}
