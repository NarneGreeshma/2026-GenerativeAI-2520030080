import logging
import os
import re

import torch
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification

logger = logging.getLogger(__name__)

# ---------------------------------------------------------
# MODEL CONFIGURATION
# ---------------------------------------------------------

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "bert_resume_finetuned"
)

HF_MODEL_ID = "narnegreeshma/hrmodelselect-bert"

MAX_LENGTH = 512
DEFAULT_STRATEGY = "head"
CHUNK_STRIDE = 128
MAX_CHUNKS = 8
TOP_K = 3
LOW_CONFIDENCE_THRESHOLD = 0.30


# ---------------------------------------------------------
# TOKEN CONFIGURATION
# ---------------------------------------------------------

def get_huggingface_token():
    """
    Get Hugging Face token from environment variables
    or Streamlit Cloud secrets.
    """

    token = os.getenv("HF_TOKEN")

    if token:
        return token

    try:
        token = st.secrets.get("HF_TOKEN")
        if token:
            return token
    except Exception:
        pass

    return None


# ---------------------------------------------------------
# MODEL SOURCE SELECTION
# ---------------------------------------------------------

def get_model_source():
    """
    Use local trained weights when available.
    Otherwise, download from private Hugging Face repo.
    """

    local_weights = os.path.join(
        MODEL_PATH,
        "model.safetensors"
    )

    local_pytorch_weights = os.path.join(
        MODEL_PATH,
        "pytorch_model.bin"
    )

    if (
        os.path.isfile(local_weights)
        or os.path.isfile(local_pytorch_weights)
    ):
        logger.info("Loading BERT from local directory.")
        return MODEL_PATH, None

    logger.info("Local BERT weights unavailable. Using Hugging Face.")

    token = get_huggingface_token()

    if not token:
        raise RuntimeError(
            "Hugging Face access token is missing. "
            "Add HF_TOKEN to Streamlit Cloud Secrets."
        )

    return HF_MODEL_ID, token


# ---------------------------------------------------------
# MODEL HEALTH CHECK
# ---------------------------------------------------------

def _check_model_health(model, load_info):

    cfg = model.config
    n = cfg.num_labels

    names = [cfg.id2label.get(i) for i in range(n)]

    if any(nm is None for nm in names):
        logger.error(
            "id2label has gaps; expected keys 0..%d",
            n - 1
        )

    elif all(
        re.fullmatch(r"LABEL_\d+", str(nm))
        for nm in names
    ):
        logger.error(
            "Generic LABEL_n names found in id2label."
        )

    if len(set(names)) != len(names):
        logger.error(
            "Duplicate category names: %s",
            names
        )

    if any(
        cfg.label2id.get(nm) != i
        for i, nm in enumerate(names)
    ):
        logger.error(
            "label2id is not the inverse of id2label."
        )

    head_missing = [
        k for k in load_info.get("missing_keys", [])
        if "classifier" in k
    ]

    if head_missing:
        logger.error(
            "Classifier head missing from checkpoint. "
            "Predictions may be unreliable: %s",
            head_missing
        )


# ---------------------------------------------------------
# LOAD BERT
# ---------------------------------------------------------

@st.cache_resource
def load_bert():
    """
    Load fine-tuned BERT from local storage or Hugging Face.
    """

    model_source, token = get_model_source()

    logger.info("Loading BERT from: %s", model_source)

    tokenizer = AutoTokenizer.from_pretrained(
        model_source,
        token=token
    )

    model, load_info = (
        AutoModelForSequenceClassification.from_pretrained(
            model_source,
            token=token,
            output_loading_info=True
        )
    )

    model.eval()

    _check_model_health(model, load_info)

    logger.info("BERT model loaded successfully.")

    return tokenizer, model


# ---------------------------------------------------------
# ORIGINAL HEAD-BASED PREDICTION
# ---------------------------------------------------------

def _probabilities_head(text, tokenizer, model):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )

    with torch.no_grad():
        outputs = model(**inputs)

    return torch.softmax(
        outputs.logits,
        dim=-1
    )[0]


# ---------------------------------------------------------
# CHUNK-BASED PREDICTION
# ---------------------------------------------------------

def _probabilities_chunks(text, tokenizer, model):

    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
        stride=CHUNK_STRIDE,
        return_overflowing_tokens=True
    )

    enc.pop("overflow_to_sample_mapping", None)

    enc = {
        k: v[:MAX_CHUNKS]
        for k, v in enc.items()
    }

    n = enc["input_ids"].shape[0]

    parts = []

    with torch.no_grad():

        for i in range(0, n, 8):

            batch = {
                k: v[i:i + 8]
                for k, v in enc.items()
            }

            logits = model(**batch).logits

            parts.append(
                torch.softmax(logits, dim=-1)
            )

    return torch.cat(parts).mean(dim=0)


# ---------------------------------------------------------
# RESUME CLASSIFICATION
# ---------------------------------------------------------

def classify_resume(text, strategy=DEFAULT_STRATEGY):
    """
    Classify resume into one of the model's job categories.

    Returns:
        predicted_category
        similarity_scores
        confidence
        best_similarity
        top_k
        low_confidence
        num_tokens
        truncated
        strategy
    """

    tokenizer, model = load_bert()

    if strategy == "chunks":

        probabilities = _probabilities_chunks(
            text,
            tokenizer,
            model
        )

    else:

        strategy = "head"

        probabilities = _probabilities_head(
            text,
            tokenizer,
            model
        )

    predicted_index = torch.argmax(
        probabilities
    ).item()

    predicted_category = (
        model.config.id2label[predicted_index]
    )

    similarity_scores = {
        model.config.id2label[i]: round(
            probabilities[i].item(),
            4
        )
        for i in range(len(probabilities))
    }

    confidence = round(
        probabilities[predicted_index].item(),
        4
    )

    num_tokens = len(
        tokenizer(
            text,
            truncation=False,
            verbose=False
        )["input_ids"]
    )

    top_idx = torch.topk(
        probabilities,
        k=min(TOP_K, len(probabilities))
    ).indices.tolist()

    return {
        "predicted_category": predicted_category,

        "similarity_scores": similarity_scores,

        "confidence": confidence,

        "best_similarity": confidence,

        "top_k": [
            {
                "category": model.config.id2label[i],
                "probability": round(
                    probabilities[i].item(),
                    4
                )
            }
            for i in top_idx
        ],

        "low_confidence": (
            confidence < LOW_CONFIDENCE_THRESHOLD
        ),

        "num_tokens": num_tokens,

        "truncated": (
            strategy == "head"
            and num_tokens > MAX_LENGTH
        ),

        "strategy": strategy
    }