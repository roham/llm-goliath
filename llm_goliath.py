"""llm-goliath — registers the `goliath` model (GLM-5.2-FP8 on Modal 8×B200, 1M).

Goliath auth is via custom `Modal-Key`/`Modal-Secret` headers (NOT Bearer), so it
can't use llm's stock `api_key_name`/Bearer path. This plugin resolves the Modal
keys from GSM (roham-modal-goliath-{key,secret} in dl-ai-janitor) at register
time — with env-var fallbacks GOLIATH_MODAL_KEY/GOLIATH_MODAL_SECRET for local
dev / VMs without gcloud. Registers the model only if keys are available.

Per SPEC-011 goliath-cutover. The `goliath` alias is what the council plugin's
`-m goliath` / `-j goliath` invocations resolve against.
"""
from __future__ import annotations
import os
import subprocess

import llm
from llm.default_plugins.openai_models import Chat

GOLIATH_URL = "https://r-89837--goliath-serve.modal.run/v1"
GOLIATH_MODEL_ID = "goliath"
GSM_PROJECT = "dl-ai-janitor"


def _gsm(name: str) -> str:
    """Read a GSM secret. Returns '' if gcloud is unavailable / secret unreadable."""
    try:
        return subprocess.run(
            ["gcloud", "secrets", "versions", "access", "latest",
             "--secret", name, "--project", GSM_PROJECT],
            capture_output=True, text=True, check=True, timeout=15,
        ).stdout.strip()
    except Exception:
        return ""


def _modal_keys() -> tuple[str, str]:
    """Resolve Modal-Key/Modal-Secret. Env vars override GSM (for local dev)."""
    key = os.environ.get("GOLIATH_MODAL_KEY") or _gsm("roham-modal-goliath-key")
    secret = os.environ.get("GOLIATH_MODAL_SECRET") or _gsm("roham-modal-goliath-secret")
    return key, secret


class GoliathChat(Chat):
    """Goliath chat model. Auth = Modal-Key/Modal-Secret headers (not Bearer)."""

    can_stream = True

    def __init__(self, modal_key: str, modal_secret: str):
        super().__init__(
            model_id=GOLIATH_MODEL_ID,
            model_name=GOLIATH_MODEL_ID,
            api_base=GOLIATH_URL,
            # OpenAI client requires an api_key; Modal ignores it (auth is in headers).
            # needs_key stays None (set by the loader when api_base is present) → DUMMY_KEY.
            headers={
                "Modal-Key": modal_key,
                "Modal-Secret": modal_secret,
            },
            reasoning=True,  # GLM-5.2 is a reasoning model
        )

    def __str__(self) -> str:
        return "Goliath: goliath (GLM-5.2-FP8, 8x B200, 1M)"


@llm.hookimpl
def register_models(register):
    key, secret = _modal_keys()
    if not key or not secret:
        # No keys → don't register (llm -m goliath will report "unknown model",
        # which is the right failure mode rather than a runtime 401).
        return
    register(GoliathChat(key, secret), aliases=("goliath-glm-5.2",))
