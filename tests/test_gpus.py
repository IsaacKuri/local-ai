"""Which card is used in a PC with several, and what WSL2 leaves of it. The tools of the drivers are simulated."""
import json
import os
import subprocess

import pytest
from conftest import REPO

from localai_cli import builds, config, headroom as hr, patches, stats, updates
from localai_cli.config import Gpu, PatchSpec

SMI = '''#!/bin/bash
# an RTX 3060, then two RTX 4090
case "$*" in
  *compute_cap*) printf '%s\\n' "0x250310DE, 8.6, 12288" "0x268410DE, 8.9, 24564" "0x268410DE, 8.9, 24564" ;;
  *index,pci.device_id*) printf '%s\\n' "0, 0x250310DE" "1, 0x268410DE" "2, 0x268410DE" ;;
  *) printf '%s\\n' "0x250310DE, 12288" "0x268410DE, 24564" "0x268410DE, 24564" ;;
esac
'''
ROCM = '''#!/bin/bash
printf '%s\\n' "  Name:                    gfx1036" "  Chip ID:                 5710(0x164e)" \\
              "  Name:                    gfx1100" "  Chip ID:                 29772(0x744c)"
'''


@pytest.fixture
def sh(home, tmp_path):
    for name, text in (("nvidia-smi", SMI), ("rocminfo", ROCM)):
        (tmp_path / name).write_text(text)
        (tmp_path / name).chmod(0o755)

    def run(script, **env):
        head = f"set -euo pipefail; REPO_ROOT={REPO}; GPU_DB_DIR={REPO}/gpu-db; . {REPO}/lib/common.sh; . {REPO}/lib/gpu.sh; "
        r = subprocess.run(["bash", "-c", head + script], env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", **env},
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        return r.stdout.strip()
    return run


def test_the_right_one_of_two_equal_cards(sh):
    for pci, nth, want in (("10de:2684", "0", "1"), ("10de:2684", "1", "2"), ("10de:2684", "7", "1"), ("10de:2503", "0", "0"),
                           ("10de:ffff", "0", ""), ("10de:2684", "", "1")):
        assert sh("ik_cuda_index", GPU_PCI=pci, GPU_NTH=nth) == want, (pci, nth)


def test_an_unknown_card_gets_its_own_facts(sh):
    """Not those of the first card in the PC."""
    ask = 'known=$(mktemp -d); cp $GPU_DB_DIR/archs.tsv $known; : > $known/known-gpus.tsv; : > $known/pci-families.tsv; GPU_DB_DIR=$known; ' \
          'gpu_vram_detect() { :; }; gpu_resolve %s %s x; echo "$G_ARCH $G_VRAM"; rm -r $known'
    assert sh(ask % ("10de", "2684")) == "sm_89 23" and sh(ask % ("10de", "2503")) == "sm_86 12"
    assert sh(ask % ("1002", "744c")).split()[0] == "gfx1100" and sh(ask % ("1002", "164e")).split()[0] == "gfx1036"


def test_equal_cards_are_registered_apart(sh, home):
    """Two of one make next to a card of another make."""
    src = (REPO / "install.sh").read_text()
    step = src[src.index("step_gpus() {"):src.index("# _confirm_arch <name>")]
    sh(step + r'''
      step() { :; }; _confirm_arch() { PICKED_ARCH="$3"; }; menu_multi() { MENU_RESULTS=(0 1 2); }; menu_select() { MENU_RESULT=2; }
      gpu_detect() { printf '8086\te211\tArc\tx\n10de\t2684\tRTX 4090\tx\n10de\t2684\tRTX 4090\tx\n'; }
      gpu_vram_detect() { echo 24; }; step_gpus''')
    gpus, selected = config.load_gpus()
    assert [(g.vendor, g.nth) for g in gpus] == [("intel", 0), ("nvidia", 0), ("nvidia", 1)] and selected == "gpu2"
    assert gpus[2].name == f"{gpus[1].name} #2"
    assert sh("ik_cuda_index", GPU_PCI="10de:2684") == "2"            # a helper on its own reads the registry


def test_the_meter_reads_the_selected_card(tmp_path):
    for nth, gib in ((0, 1), (1, 20)):
        s = stats.NvidiaSmiSampler("10de:2684", nth)
        for line in ("0, 0x250310DE, 5120, 1", "1, 0x268410DE, 1024, 2", "2, 0x268410DE, 20480, 3") * 2:
            s.parse(line)
        assert s.vram_bytes == gib << 30
    for i in range(2):
        d = tmp_path / f"0000:0{i}:00.0"
        d.mkdir()
        for name, text in (("vendor", "0x1002"), ("device", "0x744c"), ("mem_info_vram_used", str(i + 1))):
            (d / name).write_text(text)
    for nth, used in ((0, 1), (1, 2), (5, 1)):
        s = stats.AmdSysfsSampler("1002:744c", nth, root=str(tmp_path))
        s.sample()
        assert s.vram_bytes == used


def test_builds_follow_the_selected_card(ctx, eng, install):
    """The build kept for the other make comes back by itself; without one the engine is named."""
    a, b = ctx.gpu, Gpu("gpu1", "other", "Other card", "o1", "eeee:0001", vram_gib=16)
    install("v1", test=False)
    ctx.gpu = b
    assert builds.follow_gpu(ctx) == ([], [eng.name])                  # nothing made for it yet
    install("v2", test=False)
    assert builds.follow_gpu(ctx) == ([], [])
    ctx.gpu = a
    assert builds.follow_gpu(ctx) == ([eng.name], []) and updates.installed_version(ctx, eng) == "v1"
    ctx.gpu = b
    assert builds.follow_gpu(ctx) == ([eng.name], []) and updates.installed_version(ctx, eng) == "v2"


@pytest.fixture
def wsl(ctx, home, monkeypatch):
    f = home / "config/cards/test-card.toml"
    f.write_text(f.read_text() + 'pci_ids = ["ffff:0001"]\nwsl_reserved_gib = 1.7\n')
    monkeypatch.setattr(config, "platform_id", lambda: "wsl")
    ctx.reload()
    return ctx


def test_what_wsl_leaves_of_the_card(wsl, monkeypatch):
    small, big = (wsl.find_preset(p)[2] for p in ("fake-small", "fake-big"))      # ~12 and 23.5 of 24 GiB
    need = hr.vram_need(wsl, small) or 0
    assert hr.vram_room(wsl, small, hr.Values(), 0) == pytest.approx(21.3)         # no display on the card: nearly all of it
    assert hr.vram_room(wsl, small, hr.Values(), 2) == pytest.approx(19.3)
    assert hr.vram_room(wsl, small, hr.Values(), None) == pytest.approx(17.3)      # unknown: as if the desktop were busy
    small.vram_gib = 17.0
    assert hr.vram_room(wsl, small, hr.Values(), 5) == pytest.approx(17.0)         # what it needs comes before what stays free
    assert hr.vram_room(wsl, small, hr.Values(), 6) == pytest.approx(16.3)         # never more than there is
    small.vram_gib = need
    big.vram_gib = 0
    assert hr.check(wsl, big, hr.Values(vram_gib=0.1), None) is None                # only an estimate
    big.vram_gib = 23.5
    a = hr.check(wsl, big, hr.Values(vram_gib=0.1), None)
    assert "WSL2 can use only 22.3 GiB" in a.text and a.context
    assert hr.check(wsl, big, hr.Values(vram_gib=0), None) is None                  # turned off
    monkeypatch.setattr(config, "platform_id", lambda: "linux")
    assert hr.vram_room(wsl, small, hr.Values(), None) == 0 and hr.vram_room(wsl, small, hr.Values(), 2) == pytest.approx(21)
    assert hr.check(wsl, big, hr.Values(vram_gib=0.1), None) is None


def test_vllm_takes_what_is_free():
    def share(**kw):
        env = {**os.environ, "ENGINE_SRC": "/nothing", "GPU_VENDOR": "nvidia", "GPU_VRAM_GIB": "24", "MODEL_DIR": "/m/x", **kw}
        out = subprocess.run([REPO / "engines/vllm/helpers/engine.sh", "args"], env=env, capture_output=True, text=True, check=True).stdout.split()
        return float(out[out.index("--gpu-memory-utilization") + 1])
    assert share(IK_VRAM_ROOM_MB="19456") == 0.75 and share(IK_VRAM_ROOM_MB="24576") == 0.9
    assert share(IK_VRAM_ROOM_MB="19456", GPU_UTIL="0.5") == 0.5 and share(IK_VRAM_ROOM_MB="19456", IK_VRAM_RESERVE_MB="12288") == 0.5


def test_a_split_patch_counts_for_older_builds(ctx, eng, install, monkeypatch):
    """Builds and choices made before a patch was split keep working."""
    monkeypatch.setattr(patches, "platform_id", lambda: "wsl")
    (eng.dir / "patches").mkdir()
    (eng.dir / "patches/x.patch").write_text("x")
    eng.patches = [PatchSpec("whole", "Whole", files=["patches/x.patch"])]
    install("v1", test=False)
    eng.patches = [PatchSpec(i, i, files=["patches/x.patch"], replaces=["whole"]) for i in ("a", "b")]
    eng.models["fake-model"].needs_patches = ["a", "b"]
    assert patches.missing(ctx, eng) == [] and patches.blocker(ctx, eng, "fake-model") is None
    patches.set_off(eng, {"whole"})
    assert patches.turned_off(eng) == {"a", "b"} and patches.wanted(ctx, eng) == []
    patches.set_off(eng, {"b"})
    assert [p.id for p in patches.wanted(ctx, eng)] == ["a"]
    assert json.loads((config.CONFIG_DIR / "settings.json").read_text())["patches_off"] == {"fake": ["b"]}


def test_driver_settings_can_be_overridden(sh):
    show = "ik_intel_driver; ik_intel_debug_key KEY_A 1; ik_intel_debug_key KEY_B ''; echo $ZE_ENABLE_ALT_DRIVERS $NEOReadDebugKeys $KEY_A ${KEY_B-unset}"
    assert sh(show) == "libze_intel_gpu.so.1 1 1 unset"
    assert sh(show, ZE_ENABLE_ALT_DRIVERS="mine", KEY_A="7") == "mine 1 7 unset"
