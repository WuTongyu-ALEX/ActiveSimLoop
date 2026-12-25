"""
Windows Native Compatibility Layer for ActiveSimLoop.

Solves two classic Windows C++/CUDA UTF-8 path bottlenecks when a workspace resides
under a directory containing non-ASCII characters (e.g. Chinese folder names):
1. MuJoCo C++ `fopen()` ANSI path failure on MJCF meshes/textures -> transparently
   loads referenced asset files via Python's UTF-16-safe `pathlib.Path.read_bytes()`
   into MuJoCo's in-memory VFS `assets` dictionary with pure-ASCII virtual keys
   that preserve exact file basenames (so inferred MJCF mesh/texture names stay intact).
2. NVIDIA Warp / NVRTC `-I` header & kernel cache ANSI path failure -> mirrors
   `warp/native` C++/CUDA headers (~3.7 MB) to a pure-ASCII cache directory and
   points `warp.config.kernel_cache_dir` and `warp._src.build.warp_home` there.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional

_PATCH_INSTALLED = False


def _is_pure_ascii(text: str) -> bool:
    try:
        text.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def get_writable_ascii_cache_dir() -> Path:
    """Locate a pure-ASCII writable cache directory on Windows."""
    candidates = []
    env_override = os.environ.get("ASL_ASCII_CACHE_DIR")
    if env_override:
        candidates.append(Path(env_override))

    candidates.append(Path(tempfile.gettempdir()) / "ActiveSimLoop_cache")

    # Fallback: Antigravity brain scratch directories if running in sandbox
    brain_root = Path.home() / ".gemini" / "antigravity" / "brain"
    if brain_root.is_dir():
        for child in brain_root.iterdir():
            scratch = child / "scratch"
            if child.is_dir():
                candidates.append(scratch / "ActiveSimLoop_cache")

    for cand in candidates:
        cand_str = str(cand)
        if not _is_pure_ascii(cand_str):
            continue
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / ".write_probe"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            return cand
        except OSError:
            continue

    raise RuntimeError("Could not find a writable pure-ASCII cache directory on Windows.")


def install_windows_mujoco_utf8_vfs() -> None:
    """Patch mujoco.MjModel.from_xml_string to load non-ASCII file paths into memory VFS."""
    import mujoco

    if getattr(mujoco.MjModel.from_xml_string, "_asl_utf8_patched", False):
        return

    orig_from_xml_string = mujoco.MjModel.from_xml_string
    file_attr_pattern = re.compile(r'(\bfile\s*=\s*")([^"]+)(")')
    meshdir_pattern = re.compile(r'\bmeshdir\s*=\s*"([^"]+)"')
    texdir_pattern = re.compile(r'\btexturedir\s*=\s*"([^"]+)"')

    def patched_from_xml_string(xml: str, assets: Optional[Dict[str, bytes]] = None):
        if _is_pure_ascii(xml):
            return orig_from_xml_string(xml, assets) if assets is not None else orig_from_xml_string(xml)

        vfs_assets: Dict[str, bytes] = dict(assets) if assets is not None else {}
        meshdir_match = meshdir_pattern.search(xml)
        texdir_match = texdir_pattern.search(xml)
        extra_dirs = []
        if meshdir_match:
            extra_dirs.append(Path(meshdir_match.group(1)))
        if texdir_match:
            extra_dirs.append(Path(texdir_match.group(1)))

        path_to_vkey: Dict[str, str] = {}

        def _replace_file_attr(match: re.Match) -> str:
            prefix, raw_path, suffix = match.group(1), match.group(2), match.group(3)
            if raw_path in vfs_assets:
                return match.group(0)

            candidate = Path(raw_path)
            resolved: Optional[Path] = None
            if candidate.is_file():
                resolved = candidate
            else:
                for base_dir in extra_dirs:
                    alt = base_dir / raw_path
                    if alt.is_file():
                        resolved = alt
                        break

            if resolved is None:
                return match.group(0)

            resolved_key = str(resolved.resolve())
            if resolved_key not in path_to_vkey:
                short_hash = hashlib.md5(resolved_key.encode("utf-8")).hexdigest()[:8]
                # Keep exact basename so MuJoCo's inferred mesh/texture names remain unchanged
                vkey = f"vfs_{short_hash}/{resolved.name}"
                vfs_assets[vkey] = resolved.read_bytes()
                path_to_vkey[resolved_key] = vkey

            return f"{prefix}{path_to_vkey[resolved_key]}{suffix}"

        rewritten_xml = file_attr_pattern.sub(_replace_file_attr, xml)
        # Strip non-ASCII meshdir/texturedir if all assets were rewritten to VFS keys
        if path_to_vkey:
            rewritten_xml = re.sub(r'\s+\b(?:meshdir|texturedir)\s*=\s*"[^"]*[^\x00-\x7F][^"]*"', "", rewritten_xml)

        return orig_from_xml_string(rewritten_xml, vfs_assets)

    patched_from_xml_string._asl_utf8_patched = True  # type: ignore[attr-defined]
    mujoco.MjModel.from_xml_string = patched_from_xml_string  # type: ignore[assignment]


def install_windows_warp_ascii_bridge() -> Optional[Path]:
    """Ensure NVIDIA Warp NVRTC header include path & kernel cache are pure ASCII."""
    try:
        import warp as wp
        import warp._src.build as wp_build
    except ImportError:
        return None

    ascii_base = get_writable_ascii_cache_dir()
    warp_cache = ascii_base / "warp_cache"
    warp_cache.mkdir(parents=True, exist_ok=True)
    os.environ["WARP_CACHE_PATH"] = str(warp_cache)
    wp.config.kernel_cache_dir = str(warp_cache)
    wp.config.line_directives = False

    orig_warp_home = Path(wp_build.warp_home)
    if not _is_pure_ascii(str(orig_warp_home)):
        mirror_home = ascii_base / f"warp_home_{wp.config.version}"
        mirror_native = mirror_home / "native"
        src_native = orig_warp_home / "native"
        marker = mirror_home / ".complete"
        if src_native.is_dir() and not marker.is_file():
            shutil.copytree(src_native, mirror_native, dirs_exist_ok=True)
            marker.write_text(wp.config.version, encoding="utf-8")
        wp_build.warp_home = str(mirror_home)

    return ascii_base


def install_mujoco_robosuite_compat() -> None:
    """Bridge MuJoCo 3.3+ API changes (e.g. mj_fullM(m, d, dst) vs legacy mj_fullM(m, dst, d.qM)) for robosuite 1.5.x."""
    import mujoco

    if not getattr(mujoco.mj_fullM, "_asl_compat_patched", False):
        orig_mj_fullM = mujoco.mj_fullM

        def compat_mj_fullM(m, arg2, arg3):
            if isinstance(arg2, mujoco.MjData):
                return orig_mj_fullM(m, arg2, arg3)
            if isinstance(arg3, mujoco.MjData):
                return orig_mj_fullM(m, arg3, arg2)
            return orig_mj_fullM(m, arg2, arg3)

        compat_mj_fullM._asl_compat_patched = True  # type: ignore[attr-defined]
        mujoco.mj_fullM = compat_mj_fullM  # type: ignore[assignment]

    try:
        from robosuite.utils import binding_utils

        binding_utils.MjData.qM = property(lambda self: self._data)  # type: ignore[attr-defined]

        # Fix robosuite MjRenderContext missing gl_ctx.make_current() across env.reset() GC cycles
        render_cls = binding_utils.MjRenderContext
        if not getattr(render_cls, "_asl_gl_patched", False):
            orig_update_offscreen = render_cls.update_offscreen_size
            orig_render = render_cls.render
            orig_read_pixels = render_cls.read_pixels

            def patched_update_offscreen(self, width, height):
                self.gl_ctx.make_current()
                return orig_update_offscreen(self, width, height)

            def patched_render(self, width, height, camera_id=None, segmentation=False):
                self.gl_ctx.make_current()
                return orig_render(self, width, height, camera_id=camera_id, segmentation=segmentation)

            def patched_read_pixels(self, width, height, depth=False, segmentation=False):
                self.gl_ctx.make_current()
                return orig_read_pixels(self, width, height, depth=depth, segmentation=segmentation)

            render_cls.update_offscreen_size = patched_update_offscreen  # type: ignore[assignment]
            render_cls.render = patched_render  # type: ignore[assignment]
            render_cls.read_pixels = patched_read_pixels  # type: ignore[assignment]
            render_cls._asl_gl_patched = True  # type: ignore[attr-defined]

        # Ensure offscreen GLContext supports >= 1080p RGB-D buffers (robosuite defaults to 640x480)
        off_cls = binding_utils.MjRenderContextOffscreen
        if not getattr(off_cls, "_asl_size_patched", False):
            orig_off_init = off_cls.__init__

            def patched_off_init(self, sim, device_id, max_width=1280, max_height=1080):
                return orig_off_init(self, sim, device_id, max_width=max(max_width, 1280), max_height=max(max_height, 1080))

            off_cls.__init__ = patched_off_init  # type: ignore[assignment]
            off_cls._asl_size_patched = True  # type: ignore[attr-defined]
    except ImportError:
        pass


def setup_windows_runtime() -> None:
    """Idempotent entry point to activate all Windows native compatibility hooks."""
    global _PATCH_INSTALLED
    if _PATCH_INSTALLED:
        return

    if sys.platform == "win32":
        ascii_cache = get_writable_ascii_cache_dir()
        os.environ.setdefault("NUMBA_CACHE_DIR", str(ascii_cache / "numba"))
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ascii_cache / "torchinductor"))
        os.environ.setdefault("MPLCONFIGDIR", str(ascii_cache / "matplotlib"))

        install_windows_mujoco_utf8_vfs()
        install_windows_warp_ascii_bridge()

    install_mujoco_robosuite_compat()
    _PATCH_INSTALLED = True
