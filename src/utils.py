"""Small helper functions that more than one file needs."""

import re

import numpy as np
import torch

WORD_PATTERN = re.compile(r"[a-z0-9]+")


def clean_tokens(text):
    """Lowercase the text and keep only letters and digits.

    Everything that indexes or searches text goes through this one function.
    Earlier I was using text.lower().split() in a few places and the
    punctuation stayed stuck to the words, so 'sticky?' and 'sticky' were
    two different terms and BM25 kept missing obvious matches.
    """
    return WORD_PATTERN.findall(str(text).lower())


def flatten_list_field(value):
    """Turn a list-type field (description, features) into one plain string.

    HuggingFace gives these columns as numpy arrays, not python lists, so
    checking only isinstance(value, list) is not enough. When that check
    failed the code used to fall back to str(value) and I ended up indexing
    text like ['Soothes dry skin' 'No parabens'], brackets and all.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple, np.ndarray)):
        parts = []
        for item in value:
            if item is None:
                continue
            text = str(item).strip()
            if text:
                parts.append(text)
        return " ".join(parts)
    return str(value).strip()


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def free_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
