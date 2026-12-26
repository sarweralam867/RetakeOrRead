"""Static checks of the browser client (SRS IF-01, IF-07, NFR-06; SDD 7.3)."""

from __future__ import annotations

import re
from html.parser import HTMLParser

from retake_or_read import constants
from retake_or_read.service.settings import PACKAGE_WEB_DIR

HTML = (PACKAGE_WEB_DIR / "index.html").read_text(encoding="utf-8")
SCRIPT = (PACKAGE_WEB_DIR / "app.js").read_text(encoding="utf-8")
STYLES = (PACKAGE_WEB_DIR / "styles.css").read_text(encoding="utf-8")
# The script without its comments, for checks about what the code does.
CODE = re.sub(r"(?m)//.*$", "", re.sub(r"/\*.*?\*/", "", SCRIPT, flags=re.S))


class _Elements(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.by_id: dict[str, dict[str, str | None]] = {}
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.text: dict[str, str] = {}
        self._open: list[str] = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        self.tags.append((tag, attributes))
        if "id" in attributes:
            self.by_id[attributes["id"]] = {"tag": tag, **attributes}
        self._open.append(attributes.get("id") or "")

    def handle_endtag(self, tag):
        if self._open:
            self._open.pop()

    def handle_data(self, data):
        if self._open and self._open[-1]:
            self.text[self._open[-1]] = self.text.get(self._open[-1], "") + data


PAGE = _Elements()
PAGE.feed(HTML)


def test_page_language_title_and_single_h1():
    assert ("html", {"lang": "en"}) in PAGE.tags
    assert "<title>" in HTML and sum(1 for tag, _ in PAGE.tags if tag == "h1") == 1


def test_if01_capture_and_upload_controls_exist_as_real_buttons():
    labels = {
        "camera-toggle": "Start camera",
        "capture": "Take photo",
        "upload": "Upload or paste (Ctrl+V)",
        "retake": "Retake photo",
        "use": "Use this photo",
        "speak": "Speak result",
        "end-session": "End session",
    }
    for element_id, label in labels.items():
        element = PAGE.by_id[element_id]
        assert element["tag"] == "button" and element["type"] == "button", element_id
        assert PAGE.text[element_id].strip() == label
    file_input = PAGE.by_id["file"]
    assert file_input["type"] == "file" and file_input["accept"] == "image/jpeg,image/png"


def test_live_regions_exist_empty_from_the_start():
    status, alert, announcer = PAGE.by_id["status"], PAGE.by_id["alert"], PAGE.by_id["announcer"]
    assert status["role"] == "status" and status["aria-live"] == "polite"
    assert alert["role"] == "alert"
    assert announcer["role"] == "status" and announcer["aria-live"] == "polite"
    for region in ("status", "alert", "announcer"):
        assert PAGE.text.get(region, "").strip() == ""


def test_result_panel_has_a_heading_and_starts_hidden():
    result = PAGE.by_id["result"]
    assert "hidden" in result and result["aria-labelledby"] == "result-heading"
    assert PAGE.by_id["result-heading"]["tag"] == "h2"


def test_if07_auto_speech_is_a_switch_that_is_off_by_default():
    switch = PAGE.by_id["auto-speech"]
    assert switch["type"] == "checkbox" and switch["role"] == "switch" and "checked" not in switch
    assert re.search(r"let autoSpeech = false;", SCRIPT)


def test_timeout_warning_is_an_alert_dialog_with_a_way_to_keep_the_session():
    dialog = PAGE.by_id["timeout-dialog"]
    assert (
        dialog["tag"] == "dialog"
        and dialog["role"] == "alertdialog"
        and dialog["aria-labelledby"]
        and dialog["aria-describedby"]
    )
    assert PAGE.text["keep-session"].strip() == "Keep session"


def test_nfr06_client_uses_no_persistent_browser_storage():
    for api in (
        "localStorage",
        "sessionStorage",
        "indexedDB",
        "IndexedDB",
        "document.cookie",
        "caches",
        "serviceWorker",
        "navigator.storage",
    ):
        assert api not in CODE, api
    assert "URL.revokeObjectURL" in CODE and "pagehide" in CODE


def test_feedback_wording_has_one_source_the_server():
    for message in (
        constants.MSG_CONTINUE,
        constants.MSG_UNSURE,
        constants.MSG_RETAKE_BLUR,
        constants.MSG_RETAKE_DARK,
        constants.MSG_RETAKE_GENERAL,
        constants.MSG_REPEATED_BLUR,
    ):
        assert message not in SCRIPT and message not in HTML
    assert '"Assessing photo"' in SCRIPT  # the exact processing announcement of SDD 7.3


def test_no_third_party_requests_and_no_unsafe_script_patterns():
    for source in (HTML, SCRIPT, STYLES):
        assert not re.search(r"https?://", source), "the client must not load anything from another site"
    assert "innerHTML" not in CODE and "eval(" not in CODE and "document.write" not in CODE
    assert '<script src="app.js" defer></script>' in HTML and HTML.count("<script") == 1  # no inline scripts
    assert "style=" not in HTML  # no inline styles, so the strict Content-Security-Policy holds


def test_client_never_sends_a_session_id():
    assert "session.id" not in SCRIPT.split("function postImage")[1].split("function validResult")[0]
    assert 'form.append("image"' in SCRIPT and SCRIPT.count("form.append(") == 1


def test_preferences_are_respected_in_the_stylesheet():
    for query in ("prefers-color-scheme: dark", "prefers-reduced-motion: reduce", "forced-colors: active"):
        assert query in STYLES
    assert ":focus-visible" in STYLES and "aria-disabled" in STYLES


def test_bundled_typeface_ships_with_its_licence():
    fonts = PACKAGE_WEB_DIR / "fonts"
    assert (fonts / "atkinson-hyperlegible-next-latin-wght-normal.woff2").stat().st_size > 10_000
    assert "SIL OPEN FONT LICENSE" in (fonts / "OFL.txt").read_text(encoding="utf-8")
