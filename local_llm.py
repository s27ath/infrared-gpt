# local_llm.py
from llama_cpp import Llama
from functools import lru_cache
import os

MODEL_PATH = "models/qwen2.5-3b-instruct-q4_k_m.gguf"

@lru_cache(maxsize=1)
def _llm():
    return Llama(
        model_path=MODEL_PATH,
        n_ctx=4096,                 # keep in sync with config.N_CTX
        n_threads=os.cpu_count() or 4,
        n_batch=768,
        n_gpu_layers=999,
        use_mlock=True,
        use_mmap=True,
        verbose=False,
    )

def count_tokens(text: str) -> int:
    return len(_llm().tokenize(text.encode("utf-8")))

def generate(prompt: str, temperature: float = 0.1, max_tokens: int = 256) -> str:
    out = _llm()(
        prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=40,
        top_p=0.9,
        stop=["</s>"],
    )
    return out["choices"][0]["text"].strip()
