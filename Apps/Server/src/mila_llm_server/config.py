from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Literal

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


# The shortest context "auto" loads a model with. The server's clients are agent harnesses, whose instructions and tools
# alone take 20,000 tokens and more, so a model that cannot hold this is refused rather than served short.
MINIMUM_AUTOMATIC_CONTEXT = 65536


class ProtocolMode(str, Enum):
    openai = "openai"
    anthropic = "anthropic"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MILA_",
        env_file=".env",
        case_sensitive=False,
    )

    # Model
    model: str = Field(
        "gemma-4-12b-it-fp4",
        description=(
            "Name of an installed model in the local Mila store. Also the identifier "
            "returned in API responses -- one name, so what a client sees is what is loaded."
        ),
    )
    context_length: Annotated[int, Field(gt=0)] | Literal["auto"] = Field(
        "auto",
        description=(
            "Tokens the model holds, prompt and reply together, passed to from_store(). 'auto' "
            f"takes the longest the GPU can hold, and at least {MINIMUM_AUTOMATIC_CONTEXT}; the length actually "
            "loaded is loaded.context_length."
        ),
    )
    kv_cache: Literal["auto", "bf16", "fp8"] = Field(
        "auto",
        description=(
            "How the model holds its context, passed to from_store(). 'fp8' holds it in half the memory, and "
            "'auto' takes it for a model that needs it to hold a long context on this GPU, or runs faster with it."
        ),
    )
    draft_model: bool = Field(
        True,
        description=(
            "Use the draft model some models come with, which makes replies faster, where it fits beside the model "
            "without shortening the context."
        ),
    )
    device_index: int = Field(0, description="CUDA device ordinal.")

    # No generation defaults. A sampling knob a request leaves out is the model's own recommended setting, read from
    # its manifest by the binding, and a request that names no reply length may reply until the context is full.

    # Streaming timeouts
    keepalive_interval: float = Field(15.0, description=(
        "Seconds between SSE keepalive pings during prefill, and between checks that the client of a reply not "
        "streamed is still there."))
    decode_timeout: float = Field(30.0, description="Seconds to wait for each subsequent token during decode.")

    # Server
    host: str = Field("0.0.0.0")
    port: int = Field(8000)
    log_level: str = Field("info")

    # Protocol
    protocol: ProtocolMode = Field(ProtocolMode.openai, description="API protocol to expose.")


settings = Settings()


def required_attribution_for(license_id: str) -> str:
    """
    The attribution a license requires be displayed wherever the model is presented.

    Llama 3.1 and 3.2 section 1.b.i require "Built with Llama" on a related website, user
    interface, blogpost, about page or product documentation. A server has no interface of
    its own, so the duty lands on the two places it does present the model: what it logs at
    startup, and what /v1/models returns.

    Empty for licenses with no display duty -- Apache 2.0 and MIT require the notice travel
    with the model, not that a consumer render one.
    """
    return "Built with Llama" if license_id.startswith("llama") else ""


@dataclass
class LoadedModel:
    """
    What the store record says about the model this process loaded.

    Deliberately not configuration. Variant, instruct-tuning and what the model can do are facts
    about the weights, and an environment variable that disagreed with them could only ever be
    wrong. ModelWorker fills this in at startup; the endpoints read it per request. Nothing here
    names a family: what varies by model is the model's chat protocol, which the worker holds.
    """

    name: str = settings.model
    variant: str = ""
    instruct: bool = True

    # Declared by the manifest, for the model cards a client reads before it drives the model. A model published before
    # manifests said what it can do declares neither, and its card then says nothing rather than no.
    capabilities_declared: bool = False
    tools: bool = False
    thinking: bool = False

    # Lineage. Carried because a license that requires attribution requires it of whoever
    # presents the model, and serving it over an API is presenting it.
    base_model: str = ""
    license: str = ""

    # What the model was built to hold, as the load resolved it -- settings.context_length may
    # be "auto", so this is the number every prompt is bounded by and every model card reports.
    context_length: int = 0

    # What ran it: the library compiled into the binding, which a rebuild changes without a
    # reinstall, and the card, named by more than its CUDA ordinal -- that ordinal is not
    # nvidia-smi's, and two cards of one model differ only in their PCI address.
    mila_version: str = ""
    device: dict | None = None

    @property
    def attribution(self) -> str:
        return required_attribution_for(self.license)


loaded = LoadedModel()


def is_loaded_model(name) -> bool:
    """
    Whether a request's `model` is the one loaded, matched as the store matches a name: whatever its case. A request
    that names none asked for no other, so it is served.
    """
    return name is None or (isinstance(name, str) and name.casefold() == loaded.name.casefold())


def unknown_model_message(name) -> str:
    return f"The model '{name}' is not loaded. This server is running '{loaded.name}'."
