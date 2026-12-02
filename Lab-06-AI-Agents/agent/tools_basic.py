import os
import platform
import subprocess
import time
from datetime import datetime
import pyautogui


def open_calculator(expression: str) -> str:
    try:
        subprocess.Popen("calc.exe")
        time.sleep(1.5)
        safe_expr = "".join([c for c in expression if c in "0123456789+-*/()."])
        pyautogui.write(safe_expr, interval=0.1)
        pyautogui.press("enter")
        return f"Calculated {safe_expr} in Windows Calculator."
    except Exception as e:
        return f"Error with calculator: {e}"


def get_current_datetime() -> str:
    now = datetime.now()
    return now.strftime("%A, %d %B %Y, %I:%M %p (Sri Lanka Standard Time)")


def open_notepad_and_write(text: str) -> str:
    try:
        subprocess.Popen("notepad.exe")
        time.sleep(1.5)
        pyautogui.write(text, interval=0.05)
        return f"Opened Notepad and typed: {text}"
    except Exception as e:
        return f"Error with notepad: {e}"


def find_files(directory: str, extension: str = ".pdf") -> str:
    matches = []
    if not os.path.exists(directory):
        return f"Directory {directory} does not exist."
    for root, _, files in os.walk(directory):
        for f in files:
            if f.lower().endswith(extension.lower()):
                matches.append(os.path.join(root, f))
    return f"Found {len(matches)} matching {extension} files in {directory}."


def create_text_file(filepath: str, content: str) -> str:
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Created {filepath} successfully with {len(content)} characters."
    except Exception as e:
        return f"Error creating file: {e}"


def get_system_info() -> str:
    uname = platform.uname()
    return (
        f"OS: {uname.system} {uname.release}, "
        f"Architecture: {uname.machine}, "
        f"Processor: {uname.processor}, "
        f"Python: {platform.python_version()}"
    )
