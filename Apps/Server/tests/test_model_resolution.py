"""
ModelWorker._load: store lookup, the refuse-to-pull message, and the architecture guard.

This is the only place a startup can fail, and it had no coverage. A fake store stands in
for mila.ModelStore so all three paths run with no store on disk and no GPU -- the binding
is imported (it is a dependency) but nothing is initialized and no weights are touched.
"""
import dataclasses

import mila
import pytest

from mila_llm_server import model_worker
from mila_llm_server.config import loaded, settings
from mila_llm_server.model_worker import ModelWorker, _session_of


class FakeRecord:
    """The fields ModelWorker reads off a mila.StoredModel."""

    def __init__(
        self,
        name="gemma-4-12b-it-fp4",
        architecture="gemma",
        variant="fp4",
        instruct=True,
        base_model="google/gemma-4-12b-it",
        license="apache-2.0",
    ):
        self.name = name
        self.architecture = architecture
        # As the binding reports it: the library's family, empty for one no session loads.
        self.family = architecture if architecture in ("gemma", "llama", "qwen", "qwen4") else ""
        self.variant = variant
        self.instruct = instruct
        self.capabilities_declared = True
        self.tools = True
        self.thinking = architecture in ("gemma", "qwen", "qwen4")
        self.base_model = base_model
        self.license = license


class FakeSession:
    """What ModelWorker reads off a loaded session: the context length and the KV cache the load resolved."""

    def __init__(self, name, context_length=4096, kv_cache="bf16"):
        self.name = name
        self.context_length = context_length
        self.kv_cache = kv_cache


class FakeStore:
    """Resolves by exact name only; the real store's case-insensitivity is exercised by
    handing back a record whose name differs from what was asked for."""

    root = "/fake/store"

    def __init__(self, records=()):
        self._records = list(records)

    def locate(self, name):
        return next((r for r in self._records if r.name.lower() == name.lower()), None)

    def list(self):
        return list(self._records)


@pytest.fixture
def store(monkeypatch):
    """Installs a fake store and stubs the loaders, and restores config.loaded after.

    config.loaded is a module-level singleton the adapters read per request, so a test
    that let a mutation escape would change what every later test sees.
    """
    before = dataclasses.replace(loaded)

    holder = {"store": FakeStore(), "loaded_name": None, "session": None}

    monkeypatch.setattr(mila, "ModelStore", lambda: holder["store"])
    monkeypatch.setattr(
        mila.BpeTokenizer, "from_store", staticmethod(lambda name: f"tokenizer:{name}")
    )

    def make_session(label):
        def from_store(name, context_length, device_index, kv_cache, min_context_length, **drafting):
            holder["session"] = label
            holder["drafting"] = drafting
            holder["loaded_name"] = name
            return FakeSession(name)

        return from_store

    # The protocol comes from the record's manifest; the fake store has none, so one template stands in.
    monkeypatch.setattr(mila.ChatProtocol, "for_model", staticmethod(lambda name: mila.ChatProtocol.gemma()))
    monkeypatch.setattr(mila.GemmaModel, "from_store", staticmethod(make_session("gemma")))
    monkeypatch.setattr(mila.LlamaModel, "from_store", staticmethod(make_session("llama")))
    monkeypatch.setattr(mila.QwenModel, "from_store", staticmethod(make_session("qwen")))
    monkeypatch.setattr(mila.Qwen4Model, "from_store", staticmethod(make_session("qwen4")))

    yield holder

    for field in dataclasses.fields(before):
        setattr(loaded, field.name, getattr(before, field.name))


def test_missing_model_names_what_is_installed(store, monkeypatch):
    store["store"] = FakeStore([FakeRecord(name="Llama-3.2-3B-Instruct-fp4", architecture="llama")])
    monkeypatch.setattr(settings, "model", "gemma-4-12b-it-fp4")

    with pytest.raises(RuntimeError) as excinfo:
        ModelWorker()._load()

    message = str(excinfo.value)
    assert "gemma-4-12b-it-fp4" in message
    assert "Llama-3.2-3B-Instruct-fp4" in message
    # The refusal has to say a download is not coming, or the reading is "it failed".
    assert "loads only what is already installed" in message
    # And name the command that installs it, from the same program.
    assert "mila-server install gemma-4-12b-it-fp4" in message


def test_empty_store_says_nothing_rather_than_an_empty_list(store, monkeypatch):
    store["store"] = FakeStore([])
    monkeypatch.setattr(settings, "model", "gemma-4-12b-it-fp4")

    with pytest.raises(RuntimeError) as excinfo:
        ModelWorker()._load()

    assert "Installed: nothing." in str(excinfo.value)


def test_unservable_architecture_is_refused_at_load(store, monkeypatch):
    store["store"] = FakeStore([FakeRecord(name="gpt2-small", architecture="gpt2")])
    monkeypatch.setattr(settings, "model", "gpt2-small")

    with pytest.raises(RuntimeError) as excinfo:
        ModelWorker()._load()

    message = str(excinfo.value)
    assert "gpt2" in message
    # Naming the supported set is what makes the refusal actionable.
    assert "gemma" in message and "llama" in message and "qwen" in message


def test_each_served_architecture_loads_into_its_own_session():
    assert _session_of(FakeRecord(architecture="gemma")) is mila.GemmaModel
    assert _session_of(FakeRecord(architecture="llama")) is mila.LlamaModel
    assert _session_of(FakeRecord(architecture="qwen")) is mila.QwenModel
    assert _session_of(FakeRecord(architecture="qwen4")) is mila.Qwen4Model


def test_every_session_named_exists():
    for session in model_worker.SESSION_FOR.values():
        assert hasattr(mila, session)


def test_load_fills_loaded_from_the_record_not_from_settings(store, monkeypatch):
    # The store matches case-insensitively, so the configured spelling and the record's
    # own name can differ. What a client sees must be the record's.
    record = FakeRecord(
        name="Llama-3.1-8B-Instruct-fp4",
        architecture="llama",
        variant="fp4",
        instruct=True,
        base_model="meta-llama/Llama-3.1-8B-Instruct",
        license="llama3.1",
    )
    store["store"] = FakeStore([record])
    monkeypatch.setattr(settings, "model", "llama-3.1-8b-instruct-fp4")

    ModelWorker()._load()

    assert loaded.name == "Llama-3.1-8B-Instruct-fp4"
    assert loaded.variant == "fp4"
    assert loaded.instruct is True
    assert loaded.base_model == "meta-llama/Llama-3.1-8B-Instruct"
    assert loaded.license == "llama3.1"
    # Section 1.b.i: serving a Llama over an API is presenting it.
    assert loaded.attribution == "Built with Llama"
    assert store["session"] == "llama"
    assert store["loaded_name"] == "Llama-3.1-8B-Instruct-fp4"


def test_gemma_record_selects_the_gemma_session_and_asks_no_attribution(store, monkeypatch):
    store["store"] = FakeStore([FakeRecord()])
    monkeypatch.setattr(settings, "model", "gemma-4-12b-it-fp4")

    ModelWorker()._load()

    assert store["session"] == "gemma"
    # Apache 2.0 requires the notice travel with the model, not that a server render one.
    assert loaded.attribution == ""


def test_qwen_record_selects_the_qwen_session(store, monkeypatch):
    # The regression this pins: the session was chosen by `gemma if ... else llama`, so the
    # first qwen record admitted would have been loaded into a LlamaModel.
    record = FakeRecord(
        name="Qwen3.8-27B-fp4",
        architecture="qwen",
        variant="fp4",
        base_model="Qwen/Qwen3.8-27B",
        license="apache-2.0",
    )
    store["store"] = FakeStore([record])
    monkeypatch.setattr(settings, "model", "Qwen3.8-27B-fp4")

    ModelWorker()._load()

    assert store["session"] == "qwen"
    assert loaded.attribution == ""

    # The card claims a tool loop only where both halves are wired. Qwen's are: the prompt
    # renders the trained <tools> section and the raw turn is parsed for a <tool_call> span,
    # both through the runtime's own grammar.
    from mila_llm_server.protocols.openai.models import OpenAIModelsAdapter

    card = OpenAIModelsAdapter().format_models_response()["data"][0]
    assert card["capabilities"]["tools"] is True


def test_a_model_that_does_not_say_what_it_can_do_is_not_reported_as_unable(store, monkeypatch):
    # A manifest from before capabilities reads false for each of them, which is not a no.
    record = FakeRecord()
    record.capabilities_declared = record.tools = record.thinking = False
    store["store"] = FakeStore([record])
    monkeypatch.setattr(settings, "model", record.name)

    ModelWorker()._load()

    from mila_llm_server.protocols.openai.models import OpenAIModelsAdapter

    card = OpenAIModelsAdapter().format_models_response()["data"][0]
    assert "supports_reasoning" not in card
    assert "capabilities" not in card


def test_qwen4_record_selects_its_own_session(store, monkeypatch):
    # Its architecture begins with "qwen", and Qwen 3.8's session cannot load it.
    record = FakeRecord(
        name="qwen4-35b-a3b-q4_0",
        architecture="qwen4",
        variant="q4_0",
        base_model="Qwen/Qwen4-35B-A3B",
        license="apache-2.0",
    )
    store["store"] = FakeStore([record])
    monkeypatch.setattr(settings, "model", "qwen4-35b-a3b-q4_0")

    ModelWorker()._load()

    assert store["session"] == "qwen4"
    assert store["loaded_name"] == "qwen4-35b-a3b-q4_0"
    assert loaded.variant == "q4_0"


def test_qwen_codebook_variant_reaches_the_session_unchanged(store, monkeypatch):
    # The codebook build is a variant no other family has, and the record is the only thing
    # that knows the weights carry it -- MIS must not translate or default it away.
    store["store"] = FakeStore([
        FakeRecord(
            name="Qwen3.8-27B-cb2-3",
            architecture="qwen",
            variant="cb2-3",
            license="apache-2.0",
        )
    ])
    monkeypatch.setattr(settings, "model", "Qwen3.8-27B-cb2-3")

    ModelWorker()._load()

    assert loaded.variant == "cb2-3"
    assert store["loaded_name"] == "Qwen3.8-27B-cb2-3"


def test_reported_identifier_is_the_loaded_name_not_the_configured_one(store, monkeypatch):
    # The regression this pins: the identifier was a module constant bound to
    # settings.model at import, before the worker had resolved anything, so a
    # case-insensitive store match reported a name that was never loaded.
    from mila_llm_server.protocols.openai.models import OpenAIModelsAdapter

    store["store"] = FakeStore(
        [FakeRecord(name="Llama-3.1-8B-Instruct-fp4", architecture="llama", license="llama3.1")]
    )
    monkeypatch.setattr(settings, "model", "llama-3.1-8b-instruct-fp4")

    ModelWorker()._load()
    card = OpenAIModelsAdapter().format_models_response()["data"][0]

    assert card["id"] == "Llama-3.1-8B-Instruct-fp4"
    assert card["slug"] == "Llama-3.1-8B-Instruct-fp4"
    assert card["display_name"] == "Llama-3.1-8B-Instruct-fp4"
    # Section 1.b.i again: this endpoint is where a client presents the model to a person,
    # and it served no lineage at all until the fields were added to the live card.
    assert card["attribution"] == "Built with Llama"
    assert card["license"] == "llama3.1"


def test_anthropic_serves_models_with_attribution(store, monkeypatch):
    # The Anthropic protocol had no /v1/models at all, so a licence that requires displayed
    # attribution was discharged by a startup log line and nothing else.
    from mila_llm_server.protocols.anthropic import AnthropicAdapter

    store["store"] = FakeStore(
        [FakeRecord(name="Llama-3.1-8B-Instruct-fp4", architecture="llama", license="llama3.1")]
    )
    monkeypatch.setattr(settings, "model", "llama-3.1-8b-instruct-fp4")

    ModelWorker()._load()
    payload = AnthropicAdapter().format_models_response()
    card = payload["data"][0]

    assert card["type"] == "model"
    assert card["id"] == "Llama-3.1-8B-Instruct-fp4"
    assert card["attribution"] == "Built with Llama"
    # Anthropic's pagination envelope, not OpenAI's {"object": "list"}.
    assert payload["has_more"] is False


def test_both_adapters_are_models_capable():
    """The factory registers /v1/models only for a ModelsCapable adapter, so this is the
    property that decides whether the endpoint exists at all."""
    from mila_llm_server.protocols.anthropic import AnthropicAdapter
    from mila_llm_server.protocols.base import ModelsCapable
    from mila_llm_server.protocols.openai import OpenAIAdapter

    assert issubclass(OpenAIAdapter, ModelsCapable)
    assert issubclass(AnthropicAdapter, ModelsCapable)
    assert AnthropicAdapter().models_path == "/v1/models"


@pytest.mark.parametrize("family, passed", [("gemma", True), ("qwen4", True), ("llama", False), ("qwen", False)])
@pytest.mark.parametrize("wanted", [True, False])
def test_the_draft_model_setting_reaches_the_families_that_may_carry_one(store, monkeypatch, family, passed, wanted):
    record = FakeRecord()
    record.family = family
    store["store"] = FakeStore([record])
    monkeypatch.setattr(settings, "model", record.name)
    monkeypatch.setattr(settings, "draft_model", wanted)

    ModelWorker()._load()

    assert store["session"] == family
    assert store["drafting"] == ({"draft_model": wanted} if passed else {})


def test_load_passes_the_configured_context_device_and_kv_cache(store, monkeypatch):
    captured = {}

    def from_store(name, context_length, device_index, kv_cache, min_context_length, draft_model):
        captured["draft_model"] = draft_model
        captured["context_length"] = context_length
        captured["device_index"] = device_index
        captured["kv_cache"] = kv_cache
        return FakeSession(name, context_length)

    monkeypatch.setattr(mila.GemmaModel, "from_store", staticmethod(from_store))
    store["store"] = FakeStore([FakeRecord()])
    monkeypatch.setattr(settings, "model", "gemma-4-12b-it-fp4")
    monkeypatch.setattr(settings, "context_length", 8192)
    monkeypatch.setattr(settings, "device_index", 1)
    monkeypatch.setattr(settings, "kv_cache", "fp8")

    ModelWorker()._load()

    assert captured == {"context_length": 8192, "device_index": 1, "kv_cache": "fp8", "draft_model": True}
    assert loaded.context_length == 8192


def test_auto_context_is_the_default_and_the_card_reports_what_loaded(store, monkeypatch):
    # "auto" reaches the binding unchanged, and everything downstream -- the prompt bound and
    # both /v1/models cards -- reads the length the load chose, never the setting.
    from mila_llm_server.config import Settings
    from mila_llm_server.protocols.anthropic import AnthropicAdapter
    from mila_llm_server.protocols.openai.models import OpenAIModelsAdapter

    captured = {}

    def from_store(name, context_length, device_index, kv_cache, min_context_length, draft_model):
        captured["context_length"] = context_length
        captured["min_context_length"] = min_context_length
        return FakeSession(name, 121856)

    monkeypatch.setattr(mila.GemmaModel, "from_store", staticmethod(from_store))
    monkeypatch.delenv("MILA_CONTEXT_LENGTH", raising=False)
    monkeypatch.setattr(settings, "context_length", Settings(_env_file=None).context_length)
    store["store"] = FakeStore([FakeRecord()])
    monkeypatch.setattr(settings, "model", "gemma-4-12b-it-fp4")

    ModelWorker()._load()

    assert captured["context_length"] == "auto"
    assert captured["min_context_length"] == 65536
    assert loaded.context_length == 121856
    assert OpenAIModelsAdapter().format_models_response()["data"][0]["context_window"] == 121856
    assert AnthropicAdapter().format_models_response()["data"][0]["context_window"] == 121856


@pytest.mark.parametrize("value, expected", [("auto", "auto"), ("8192", 8192)])
def test_context_length_setting_takes_auto_or_a_number(monkeypatch, value, expected):
    from mila_llm_server.config import Settings

    monkeypatch.setenv("MILA_CONTEXT_LENGTH", value)

    assert Settings(_env_file=None).context_length == expected


@pytest.mark.parametrize("value", ["0", "-1", "long"])
def test_context_length_setting_refuses_anything_else(monkeypatch, value):
    from pydantic import ValidationError

    from mila_llm_server.config import Settings

    monkeypatch.setenv("MILA_CONTEXT_LENGTH", value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_kv_cache_setting_defaults_to_auto(monkeypatch):
    from mila_llm_server.config import Settings

    monkeypatch.delenv("MILA_KV_CACHE", raising=False)

    assert Settings(_env_file=None).kv_cache == "auto"


@pytest.mark.parametrize("value, accepted", [("auto", True), ("fp8", True), ("bf16", True), ("fp4", False), ("int8", False)])
def test_kv_cache_setting_takes_auto_bf16_or_fp8(monkeypatch, value, accepted):
    from pydantic import ValidationError

    from mila_llm_server.config import Settings

    monkeypatch.setenv("MILA_KV_CACHE", value)

    if accepted:
        assert Settings(_env_file=None).kv_cache == value
    else:
        with pytest.raises(ValidationError):
            Settings(_env_file=None)
