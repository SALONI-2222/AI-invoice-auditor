"""Per-task models with fallback, CSV report, email intake, multi-modal fallback and Langfuse tracing."""
import csv
import json
from email.message import EmailMessage
from types import SimpleNamespace

import litellm
import pytest

from config.settings import get_settings
from services import cache, llm, observability


def reply(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                           usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))


@pytest.fixture(autouse=True)
def no_redis():
    cache.set_client(SimpleNamespace(get=lambda k: None, set=lambda *a, **k: None, ping=lambda: True))
    llm.UNAVAILABLE_MODELS.clear()
    yield
    cache.set_client(None)
    llm.UNAVAILABLE_MODELS.clear()


def test_a_task_model_without_access_falls_back_to_llm_model(monkeypatch):
    calls = []

    def completion(model, messages, **kwargs):
        calls.append(model)
        if "cohere" in model:
            raise RuntimeError("AccessDeniedException: You don't have access to the model")
        return reply("translated")

    monkeypatch.setattr(litellm, "completion", completion)
    default = get_settings().llm_model
    assert llm.complete("bedrock/cohere.command-r-plus-v1:0", [{"role": "user", "content": "hi"}]) == "translated"
    assert calls == ["bedrock/cohere.command-r-plus-v1:0", default]
    # Remembered: the next call goes straight to LLM_MODEL.
    assert llm.complete("bedrock/cohere.command-r-plus-v1:0", [{"role": "user", "content": "again"}]) == "translated"
    assert calls[-1] == default and calls.count("bedrock/cohere.command-r-plus-v1:0") == 1


def test_default_model_errors_are_not_hidden(monkeypatch):
    monkeypatch.setattr(litellm, "completion", lambda **k: (_ for _ in ()).throw(RuntimeError("throttled")))
    with pytest.raises(llm.LLMError):
        llm.complete(get_settings().llm_model, [{"role": "user", "content": "x"}])


def test_csv_report_has_one_row_per_discrepancy(tmp_path, monkeypatch):
    from services.report_writer import write_reports

    monkeypatch.setattr(get_settings(), "reports_dir", str(tmp_path))
    report = {"invoice_id": "abc", "run_id": 7, "invoice": {"invoice_no": "INV-DE-003"}, "recommendation": "review",
              "discrepancies": [{"category": "business", "code": "unit_price_mismatch", "field_name": "unit_price",
                                 "line_number": 1, "invoice_value": "27.00", "erp_value": "25.00",
                                 "deviation_pct": "8", "severity": "medium", "message": "price"}],
              "line_items": [], "reasons": [], "warnings": []}
    paths = write_reports(report)
    assert set(paths) == {"json", "html", "csv"} and paths["csv"].endswith("run-7.csv")
    rows = list(csv.DictReader(open(paths["csv"], encoding="utf-8")))
    assert rows == [{"invoice_no": "INV-DE-003", "run_id": "7", "recommendation": "review", "category": "business",
                     "code": "unit_price_mismatch", "field_name": "unit_price", "line_number": "1",
                     "invoice_value": "27.00", "erp_value": "25.00", "deviation_pct": "8", "severity": "medium",
                     "message": "price"}]


def test_email_attachments_land_in_the_incoming_folder(tmp_path):
    from services.mail_watcher import save_attachments

    msg = EmailMessage()
    msg["From"], msg["Subject"], msg["Date"] = "billing@vendor.example", "Invoice", "Tue, 17 Nov 2026 09:00:00 +0000"
    msg.set_content("Please find the invoice attached.")
    msg.add_attachment(b"%PDF-1.4 invoice", maintype="application", subtype="pdf", filename="../../INV 9.pdf")
    msg.add_attachment(b"MZ...", maintype="application", subtype="octet-stream", filename="tool.exe")
    msg.add_attachment(b"x" * 2000, maintype="image", subtype="png", filename="big.png")
    saved = save_attachments(msg.as_bytes(), tmp_path, uid="42", max_bytes=1000)
    assert [p.name for p in saved] == ["20261117-090000_mail42_INV_9.pdf"]  # no path, no .exe, not too big
    assert saved[0].read_bytes() == b"%PDF-1.4 invoice"
    assert not list(tmp_path.glob(".*"))  # the temporary .part file was renamed


def test_unreadable_scan_is_read_by_the_vision_model(tmp_path, monkeypatch):
    from PIL import Image

    from tools import invoice_tools

    monkeypatch.setattr(get_settings(), "incoming_dir", str(tmp_path))
    image = tmp_path / "photo.png"
    Image.new("RGB", (40, 20), "white").save(image)
    monkeypatch.setattr(invoice_tools, "ocr_image", lambda path: "")
    seen = {}

    def completion(model, messages, **kwargs):
        seen["content"] = messages[-1]["content"]
        return reply("INVOICE INV-7 TOTAL 10.00 USD")

    monkeypatch.setattr(litellm, "completion", completion)
    out = invoice_tools.data_harvester(str(image), "image")
    assert out == {"text": "INVOICE INV-7 TOTAL 10.00 USD", "method": "vision-llm"}
    assert seen["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")


class FakeObservation:
    def __init__(self, log, name, fields):
        self.log, self.name, self.fields = log, name, fields

    def update(self, **fields):
        self.fields.update(fields)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.log.append((self.name, self.fields))


class FakeLangfuse:
    def __init__(self):
        self.done, self.scores = [], []

    def start_as_current_observation(self, name, as_type="span", **fields):
        return FakeObservation(self.done, name, {"as_type": as_type, **fields})

    def score_current_trace(self, name, value, comment=None):
        self.scores.append((name, value))

    def flush(self):
        pass


@pytest.fixture
def langfuse():
    fake = FakeLangfuse()
    observability.set_client(fake)
    yield fake
    observability.set_client(None)


def test_tool_and_model_calls_are_traced(langfuse, monkeypatch):
    from tools.rag_tools import response_synthesizer

    monkeypatch.setattr(litellm, "completion", lambda model, messages, **k: reply("According to [1] it is 5."))
    assert response_synthesizer("What is the total?", "[1] total 5") == "According to [1] it is 5."
    names = [(name, fields["as_type"]) for name, fields in langfuse.done]
    assert names == [(f"llm: {get_settings().rag_model}", "generation"), ("tool: response_synthesizer", "tool")]
    generation = langfuse.done[0][1]
    assert generation["usage_details"] == {"input": 10, "output": 5} and generation["output"] == "According to [1] it is 5."


def test_a_langfuse_failure_never_breaks_the_work(monkeypatch):
    class Broken:
        def start_as_current_observation(self, **k):
            raise RuntimeError("langfuse down")

    observability.set_client(Broken())
    try:
        with observability.observe("x") as obs:
            obs.update(output="fine")
            value = 42
        assert value == 42
    finally:
        observability.set_client(None)


def test_traces_are_masked_before_export():
    masked = observability._mask({"input": "card 4111 1111 1111 1111, mail ap@vendor.com",
                                  "nested": ["AKIAABCDEFGHIJKLMNOP"]})
    assert json.dumps(masked).count("4111 1111") == 0 and "[email]" in masked["input"]
    assert masked["nested"] == ["[aws_access_key removed]"]


# --------------------------------------------------------------------------- POST /upload
def test_upload_saves_into_incoming_and_explains_a_permission_problem(tmp_path, monkeypatch):
    from pathlib import Path

    from fastapi.testclient import TestClient

    import app as agent_app
    from config.settings import get_settings

    monkeypatch.setattr(get_settings(), "incoming_dir", str(tmp_path))
    client = TestClient(agent_app.app)  # no `with`: the startup (database, watcher) is not run
    body = client.post("/upload", params={"file_name": "INV 1.pdf"}, content=b"%PDF-1.4 test").json()
    assert (tmp_path / body["saved"]).read_bytes() == b"%PDF-1.4 test"
    assert client.post("/upload", params={"file_name": "notes.exe"}, content=b"x").status_code == 415

    def denied(self, data):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "write_bytes", denied)
    response = client.post("/upload", params={"file_name": "INV-2.pdf"}, content=b"%PDF-1.4 test")
    assert response.status_code == 500
    assert "Permission denied" in response.json()["detail"] and "chmod" in response.json()["detail"]
