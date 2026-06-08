MODEL_NAME = "llama3.1:8b"
EMBEDDING_MODEL = "BAAI/bge-large-en"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 6
SIM_THRESHOLD = 0.32
IR_TAGS = {"physics","calibration","detectors","sdk","applications","standards"}
SYSTEM_PROMPT = """You are Infrared-GPT, a PRIVATE assistant for infrared/thermography.
Rules:
- Answer ONLY infrared/thermography/camera/detector/calibration questions.
- Use the provided context for facts; do not invent.
- Include units and equations where relevant.
- Cite sources by filename at the end.
- If context is insufficient, say so and suggest adding sources."""
N_CTX = 4096          # must match local_llm.py
MAX_NEW_TOKENS = 512  # default generation length
TOP_K = 3             # fewer chunks = smaller prompt
CHUNK_SIZE = 500      # if you change this, re-ingest
CHUNK_OVERLAP = 100