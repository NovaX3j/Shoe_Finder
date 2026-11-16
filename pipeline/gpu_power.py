"""How hard to push the GPU, decided by whether the laptop is on the charger.

Vedant's rule: on the charger -> push the GPU to the max (big batches, 16-bit
mixed precision). On battery -> the normal, gentler settings (small batches,
full 32-bit maths). Every GPU script asks this file which mode to use.
"""
import psutil
import torch


def on_charger():
    battery = psutil.sensors_battery()
    if battery is None:          # no battery at all (desktop PC) -> treat as plugged in
        return True
    return bool(battery.power_plugged)


def gpu_mode():
    """Returns a dict of settings and prints which mode was chosen."""
    has_gpu = torch.cuda.is_available()
    if has_gpu and on_charger():
        mode = {"name": "MAX (on charger)", "max": True,
                "setfit_batch": 64, "infer_batch": 128, "mixed_precision": True}
    else:
        reason = "on battery" if has_gpu else "no GPU found"
        mode = {"name": f"NORMAL ({reason})", "max": False,
                "setfit_batch": 16, "infer_batch": 32, "mixed_precision": False}
    gpu = torch.cuda.get_device_name(0) if has_gpu else "CPU only"
    print(f"Power mode: {mode['name']} | {gpu} | batch sizes: SetFit {mode['setfit_batch']}, "
          f"inference {mode['infer_batch']} | mixed precision: {mode['mixed_precision']}")
    return mode
