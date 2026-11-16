"""Keep Windows awake while long training runs.

Why: on this laptop, when the screen turns off Windows enters "Modern Standby" and
throttles programs. On 2026-11-15 that made Step 9b training ~2x slower for 15 min
(even with sleep set to "Never"). Asking Windows to keep the SYSTEM and the DISPLAY
awake prevents that. The screen stays on - turn the brightness down instead.

Use in a script:
    from keep_awake import keep_awake, allow_sleep
    keep_awake()      # at the start
    ...               # long work
    allow_sleep()     # at the end (also released automatically when the process exits)
"""
import ctypes
import sys

# Flags for SetThreadExecutionState (Windows API)
ES_CONTINUOUS = 0x80000000        # keep this setting until changed (not just one reset)
ES_SYSTEM_REQUIRED = 0x00000001   # don't sleep / go into standby
ES_DISPLAY_REQUIRED = 0x00000002  # don't turn the screen off (screen-off is what starts Modern Standby)


def keep_awake():
    """Returns True if Windows accepted the request."""
    if sys.platform != "win32":
        return False
    previous = ctypes.windll.kernel32.SetThreadExecutionState(
        ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
    return previous != 0          # 0 means the call failed


def allow_sleep():
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
