"""Action transport helpers for environments that consume assistant text."""
import re


def text_action(text):
    """Keep tool/answer tags intact while removing model thinking content."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1].strip()
    if "<think>" in text:
        return ""
    return text.strip()
