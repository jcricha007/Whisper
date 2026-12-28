"""Recognize WSL launcher errors without exposing command lines or engine logs."""
import re


def output(value):
    if isinstance(value, str):
        return value
    if not value:
        return ""
    encoding = "utf-16-le" if b"\0" in value[:256] else "utf-8"
    return value.decode(encoding, "replace").lstrip("\ufeff").replace("\r\n", "\n")


def wsl_problem(distribution, *streams):
    """Only classify explicit launcher codes. Ordinary Linux errors stay separate."""
    text = "\n".join(output(s) for s in streams)
    name = distribution if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", distribution) else "Ubuntu"
    if re.search(r"\bWsl/(?:[\w.-]+/)*E_ACCESSDENIED\b", text, re.I):
        return (f"Windows denied this session access to {name} (Wsl/E_ACCESSDENIED). "
                f"Check 'wsl.exe -d {name} --exec id -un' in your regular PowerShell. "
                "If it works there, launch WHISPER in that same user session. "
                "Changing WSL memory cannot grant access.")
    if re.search(r"\bWsl/(?:[\w.-]+/)*WSL_E_DISTRO_NOT_FOUND\b", text, re.I):
        return (f"WSL could not find {name}. Run 'wsl.exe --list --verbose' and "
                "select the registered distribution in the Slipstream configuration.")
    return None
