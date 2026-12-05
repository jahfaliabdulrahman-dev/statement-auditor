"""المرحلةُ ٢ من مراجعة الواجهة (النموذجُ الذي أقرّه المالك 2026-12-03) — كلُّ سلوكٍ جديدٍ يحرسه ضابط.

١. صفحةٌ واحدة: الكشفُ والمحادثةُ جنبًا إلى جنب، بلا تبويبات.
٢. «يحتاج نظرتك»: الصفوفُ المخالفةُ بسببها، وزرٌّ يعرضها في الجدول.
٣. لوحةُ الأدلّة (قرارُ المالك 2026-12-02): ما استشهد به الجوابُ ∪ ما دخل في الحساب افتراضًا،
   والأثرُ كلُّه خلف «اعرض كل ما فحصه».
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess

import pytest

from test_try_now import public  # noqa: F401 — السطحُ العامّ بفخّ الشبكة

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_the_page_has_no_tabs_and_puts_the_table_beside_the_chat():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "gr.Tabs()" not in app and "gr.Tab(" not in app
    assert 'elem_classes=["pane", "pane-table"]' in app and 'elem_classes=["pane", "pane-chat"]' in app
    assert app.index('"pane-table"') < app.index('"pane-chat"') < app.index("xlsx_btn = gr.Button")


def test_needs_your_look_names_the_row_and_its_reason(public):  # noqa: F811
    app, visitor = public
    sess = visitor()
    app.try_now(sess)
    assert app._suspect_nos(sess) == [22]
    body = app.needs_look_html(sess)
    assert "صفّ 22" in body and "12,327.49" in body and "فرقَ الرصيد" in body
    table, badge = app.show_suspects_in_table(sess)
    assert list(table["#"]) == [22] and "تحتاج نظرتك" in badge["value"]
    assert app.needs_look_html(visitor()) == ""          # بلا كشف ⇒ لا بطاقة


def _answer(app, sess, monkeypatch, answer="جوابٌ مصطنع", **res_kw):
    from statement_qa import qa

    res = qa.QAResult(answer=answer, sources=[], citation_mode="typed", answer_kind="figure",
                      **res_kw)
    monkeypatch.setattr(qa, "answer_question", lambda *a, **k: res)
    monkeypatch.setattr(qa, "build_llm", lambda **k: object())
    monkeypatch.setattr(app, "build_index", lambda _chunks: object())   # لا نموذجَ تضمينٍ في الضابط
    history, _q, sess = app.prepare_ask("سؤال", [], sess)
    return app.ask_followup(history, "sk-or-test", sess)


def test_the_evidence_shows_what_built_the_answer_and_folds_the_search(public, monkeypatch):  # noqa: F811
    app, visitor = public
    sess = visitor()
    app.try_now(sess)
    # جمعَ الحسابُ ٤ صفوف واستشهد النموذجُ بثلاث (وأحدُها بلا شاهد)، ومرّ البحثُ بستّةٍ أخرى
    _chat, _src, raw, note = _answer(app, sess, monkeypatch, cited_row_ids=[7, 20, 30],
                                     computed_row_nos=[7, 20, 30, 35], unsupported_citations=[41],
                                     used_row_nos=[2, 3, 4, 5, 6, 7, 8, 20, 30, 35])
    df = raw["value"]
    # **عقدُ `/answer`:** الأثرُ كلُّه كما كان، ومعه عمودُ «بُني عليه الجواب» (مراجعةُ Gemini 2026-12-03)
    assert len(df) == 10 and app.BUILT_COL in df.columns
    built = [int(n) for n, b in zip(df["#"], df[app.BUILT_COL]) if b]
    assert built == [7, 20, 30, 35], "ما دخل في الحساب يُعلَّم كلُّه (بروفةُ CP1)"
    # **والواجهةُ** تعرض المبنيَّ عليه افتراضًا — وتحذيرُ الاستشهاد بلا شاهد لا يسقط منها (بوّابة أ-٤)
    body, shown_note, toggle, visible = app.evidence_panel(False, sess)
    assert body.count("<li>") == 4 and visible["visible"]
    assert "اعرض كل ما فحصه" in shown_note["value"] and "صف 41" in shown_note["value"]
    assert toggle["visible"] and "10 صفوف" in toggle["label"]
    body_all, all_note, *_ = app.evidence_panel(True, sess)
    assert body_all.count("<li>") == 10 and "صف 41" in all_note["value"]
    table, badge = app.show_evidence_in_table(False, sess)
    assert list(table["#"]) == [7, 20, 30, 35] and badge["visible"]
    assert len(app.show_evidence_in_table(True, sess)[0]) == 10


def test_when_nothing_is_hidden_there_is_no_toggle(public, monkeypatch):  # noqa: F811
    app, visitor = public
    sess = visitor()
    app.try_now(sess)
    _answer(app, sess, monkeypatch, cited_row_ids=[7], computed_row_nos=[7, 20], used_row_nos=[7, 20])
    body, _note, toggle, _vis = app.evidence_panel(False, sess)
    assert body.count("<li>") == 2 and not toggle["visible"]


def test_computed_rows_come_from_the_computing_tools_only():
    from statement_qa.qa_tools import computed_rows_from_trace

    trace = [{"tool": "search_rows", "row_nos": [1, 2, 3]},
             {"tool": "sum_movements", "row_nos": [3, 9]},
             {"tool": "count_movements", "row_nos": [9, 11]}]
    assert computed_rows_from_trace(trace) == [3, 9, 11]
    # page_summary تجمع الصفحةَ كلَّها ⇒ صفوفُها كلُّها بُني عليها (مراجعةُ Gemini)
    assert computed_rows_from_trace([{"tool": "page_summary", "row_nos": [1, 2, 3, 4]}]) == [1, 2, 3, 4]
    # سؤالُ قائمةٍ بلا حساب ⇒ آخرُ قائمةٍ غيرِ فارغة هي الجواب
    lists = [{"tool": "search_rows", "row_nos": [5, 6]}, {"tool": "search_rows", "row_nos": [8, 9, 10]},
             {"tool": "search_rows", "row_nos": []}]
    assert computed_rows_from_trace(lists) == [8, 9, 10]


def test_the_evidence_list_is_readable_beside_the_chat():
    """الجدولُ الكامل بعشرة أعمدةٍ لا يُقرأ في عمودٍ ضيّق ⇒ قائمةٌ مضغوطةٌ برقم الصفّ وتاريخه وبيانه ومبلغه."""
    import pandas as pd
    import app

    df = pd.DataFrame([{"#": 4, "استشهد به الجواب": "✓", "التاريخ": "2026/01/03", "الوصف": "سداد فاتورة",
                        "مدين": "733.43", "دائن": "", "الحالة": "✓"},
                       {"#": 9, "استشهد به الجواب": "", "التاريخ": "2026/01/08", "الوصف": "<b>x</b>",
                        "مدين": "", "دائن": "190.03", "الحالة": "⚠ مشبوه"}])
    out = app.evidence_list_html(df)
    assert "nan" not in app.evidence_list_html(df.assign(دائن=[float("nan"), "190.03"]))
    assert "صفّ 4" in out and "733.43 مدين" in out and "190.03 دائن" in out
    assert out.count('class="cited"') == 1 and 'class="flag"' in out
    assert "<b>x</b>" not in out, "نصُّ البيان يُهرَّب"
    assert app.evidence_list_html(pd.DataFrame()) == "" and app.evidence_list_html(None) == ""


def test_an_answer_with_citations_but_no_trace_still_shows_them(public, monkeypatch):  # noqa: F811
    """**مقيسٌ في CI (الفاحصُ الثابت 2026-12-03):** فرعُ «بلا أثر» كان يقرأ اسمًا غيرَ معرَّف ⇒ انهيار."""
    app, visitor = public
    sess = visitor()
    app.try_now(sess)
    _chat, _src, raw, _note = _answer(app, sess, monkeypatch, cited_row_ids=[9], used_row_nos=[],
                                      unsupported_citations=[9])
    assert list(raw["value"]["#"]) == [9]
    assert app.show_evidence_in_table(False, sess)[0]["#"].tolist() == [9]


# ── الجولةُ الثالثة من مراجعة Gemini (2026-12-03، بعد الدمج) ──────────────────────────────────────

def test_a_prose_answer_keeps_its_evidence_panel(public, monkeypatch):  # noqa: F811
    """جوابٌ وصفيٌّ بلا أدوات: اللوحةُ تُبنى من حالة الجلسة ⇒ كانت صفوفُه تُعاد في `/answer` ولا تظهر للمستخدم."""
    app, visitor = public
    sess = visitor()
    app.try_now(sess)
    _chat, _src, raw, note = _answer(app, sess, monkeypatch, answer="انظر الصف 9 في الصفحة 1.",
                                     cited_row_ids=[], used_row_nos=[])
    assert list(raw["value"]["#"]) == [9]
    body, panel_note, toggle, visible = app.evidence_panel(False, sess)
    assert body.count("<li>") == 1 and visible["visible"] and not toggle["visible"]
    assert "لم تُستعمل أدواتُ الحساب" in panel_note["value"] and note["visible"]


def test_choosing_a_month_ends_the_showing_only_badge():
    """«اعرضها في الكشف» ثمّ اختيارُ شهر ⇒ الجدولُ صار صفوفَ الشهر، فلا تبقى شارةُ «الصفوف التي تحتاج نظرتك»."""
    import app

    deps = app.demo.config["dependencies"]
    month = app.filter_month
    badge_id = app.table_badge._id
    chain_starts = [i for i, d in enumerate(deps) if [month._id, "input"] in [list(t) for t in d["targets"]]]
    assert chain_starts, "منتقي الشهر بلا حدث"
    # السلسلةُ تتبع `trigger_after` من أوّل حدثٍ للمنتقي حتى نهايتها
    seen, frontier = set(chain_starts), list(chain_starts)
    while frontier:
        cur = frontier.pop()
        for j, d in enumerate(deps):
            if d.get("trigger_after") == cur and j not in seen:
                seen.add(j)
                frontier.append(j)
    assert any(badge_id in deps[j]["outputs"] for j in seen), "اختيارُ الشهر لا يُطفئ الشارة"


def test_the_cap_keeps_the_rows_the_answer_was_built_on(public, monkeypatch):  # noqa: F811
    """فحصٌ بأكثر من سقف القائمة: الصفوفُ التي دخلت الحساب تبقى داخله ولو وقعت آخرَ الكشف (مراجعةُ Gemini، الجولة ٣)."""
    app, visitor = public
    sess = visitor()
    app.try_now(sess)
    monkeypatch.setattr(app, "_EVIDENCE_CAP", 20)
    used = list(range(2, 54))                                # ٥٢ صفًّا فحصها البحث
    _answer(app, sess, monkeypatch, cited_row_ids=[3], computed_row_nos=[3, 50, 51, 52], used_row_nos=used)
    body, _note, *_ = app.evidence_panel(False, sess)
    assert body.count("<li>") == 4, "الملاحظةُ تقول ٤ والقائمةُ تعرض أقلّ"
    for n in (50, 51, 52):
        assert f"صفّ {n}</b>" in body


def test_kpi_suspects_count_movements_only(public):  # noqa: F811
    """صفٌّ غيرُ حركةٍ (الرصيدُ الافتتاحيّ) خالف السلسلة ⇒ لا يدخل «تحتاج نظرتك» ولا يُنقص «المطابق»."""
    app, _visitor = public
    rows = [{"kind": "opening", "ok": False, "balance": 100, "movement": None},
            {"kind": "txn", "ok": True, "balance": 90, "movement": "-10.00"},
            {"kind": "txn", "ok": False, "balance": 70, "movement": "-15.00"},
            {"kind": "txn", "ok": False, "balance": 70, "movement": "0.00"}]   # سطرُ إجماليات: لا حركة
    assert app._n_suspect(rows) == 1
    html = app._kpi_of(rows)
    assert ">2<" in html and ">1<" in html and ">-" not in html


def test_hf_iframe_resize_js_is_wired_into_launch():
    """تمديدُ إطار Hugging Face Space موصولٌ بـ`demo.launch` ويحتوي الحماية من الارتداد."""
    import app as app_module

    js = app_module.IFRAME_RESIZE_JS
    for token in ("window.parent === window", "main.contain", "flexGrow", "parentIFrame",
                  "MutationObserver", "ResizeObserver"):
        assert token in js, f"ناقصٌ في IFRAME_RESIZE_JS: {token}"
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "js=IFRAME_RESIZE_JS" in source


def test_hf_iframe_resize_js_keeps_growing_past_four_mutations_without_looping():
    """عكسُ عطب Gradio (`consecutive_grows > 4`): يتمدّد بعد عشر زيادات ولا يدور لانهائيًّا عند الثبات."""
    node = shutil.which("node")
    if not node:
        pytest.skip("node غير مثبّت في البيئة")
    import app as app_module

    harness = r"""
const assert = require("assert");
const init = eval("(" + process.argv[1] + ")");

function makeEnv(inIframe) {
  let height = 600;
  let rafQueue = [];
  let moCbs = [];
  let roCbs = [];
  let takeRecordsCalls = 0;
  const sizeCalls = [];
  const winListeners = {};
  const docListeners = {};

  const win = {
    innerHeight: 929,
    scrollY: 0,
    addEventListener: (ev, fn) => { (winListeners[ev] ||= []).push(fn); },
    parentIFrame: {
      size: (h) => {
        sizeCalls.push(h);
        win.innerHeight = h;
      },
    },
  };
  win.parent = inIframe ? {} : win;

  const root = {
    style: { flexGrow: "1" },
    getBoundingClientRect: () => ({
      bottom: root.style.flexGrow === "0" ? height : Math.max(height, win.innerHeight),
    }),
  };
  const main = {
    firstElementChild: root,
    getBoundingClientRect: () => ({ bottom: height }),
  };

  global.window = win;
  global.document = {
    querySelector: (sel) => (sel === "main.contain" ? main : null),
    addEventListener: (ev, fn) => { (docListeners[ev] ||= []).push(fn); },
  };
  global.requestAnimationFrame = (fn) => { rafQueue.push(fn); return rafQueue.length; };
  global.MutationObserver = class {
    constructor(cb) { this.cb = cb; }
    observe() { moCbs.push(this.cb); }
    takeRecords() { takeRecordsCalls += 1; return []; }
  };
  global.ResizeObserver = class {
    constructor(cb) { this.cb = cb; }
    observe() { roCbs.push(this.cb); }
  };

  init();

  const flushRaf = () => {
    while (rafQueue.length) {
      const batch = rafQueue.splice(0, rafQueue.length);
      for (const fn of batch) fn();
    }
  };

  return {
    setHeight: (h) => { height = h; },
    triggerMo: () => { for (const cb of moCbs) cb(); },
    triggerRo: () => { for (const cb of roCbs) cb(); },
    flushRaf,
    sizeCalls,
    moCount: () => moCbs.length,
    roCount: () => roCbs.length,
    takeRecordsCalls: () => takeRecordsCalls,
    flexGrow: () => root.style.flexGrow,
  };
}

// 1) داخل إطار: ١٠ زيادات متتالية تتجاوز سقف Gradio (٤)
const env = makeEnv(true);
env.flushRaf();
for (const h of [700, 800, 900, 1000, 1100, 1200, 1300, 1400, 1500, 1600]) {
  env.setHeight(h);
  env.triggerMo();
  env.flushRaf();
}
assert.strictEqual(env.sizeCalls[env.sizeCalls.length - 1], 1632);
assert.ok(env.sizeCalls.length >= 11, "expected initial + 10 growths");
assert.strictEqual(env.flexGrow(), "1");
assert.ok(env.takeRecordsCalls() > 0);

// 2) ثبات الارتفاع: ٥ محفّزات إضافيّة بلا نداء جديد (لا ارتداد لانهائي)
const settledCount = env.sizeCalls.length;
for (let i = 0; i < 5; i++) {
  env.triggerMo();
  env.triggerRo();
  env.flushRaf();
}
assert.strictEqual(env.sizeCalls.length, settledCount);

// 3) انكماش المحتوى يعود بالارتفاع إلى 732
env.setHeight(700);
env.triggerMo();
env.flushRaf();
assert.strictEqual(env.sizeCalls[env.sizeCalls.length - 1], 732);

// 4) خارج الإطار: لا مراقبون ولا نداءات لـ parentIFrame
const standalone = makeEnv(false);
standalone.flushRaf();
assert.strictEqual(standalone.moCount(), 0);
assert.strictEqual(standalone.roCount(), 0);
assert.strictEqual(standalone.sizeCalls.length, 0);
"""
    proc = subprocess.run([node, "-e", harness, app_module.IFRAME_RESIZE_JS],
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"node failed:\n{proc.stderr}\n{proc.stdout}"


# ── إصلاحاتُ التجربة الحقيقيّة على ٣٠ ورقة (2026-12-05) ──────────────────────────────────────

def test_dropdown_height_and_rtl_arrow_css_present():
    """قائمةُ الشهر محصورةُ الارتفاع ولا تمتدّ إلى أعلى الصفحة، وسهمُ الاختيار في اليسار لا يغطّي التاريخ."""
    import app as app_module

    css = app_module.RTL_CSS
    assert "max-height: 260px !important;" in css
    assert '.options:has(> .option-list[role="listbox"])' in css
    assert "left: var(--size-3) !important;" in css
    assert "right: auto !important;" in css
    assert "padding-inline-end: var(--size-8) !important;" in css


def test_keyword_match_handles_compound_abd_names_and_middle_names():
    """مطابقةُ الاسم تتجاوز مسافة «عبد الله/عبدالله» ووجودَ اسم الأب/الجدّ في الوسط دون خلط الأقارب."""
    pytest.importorskip("langchain_core")
    from statement_qa.qa_tools import make_qa_tools

    rows = [
        {"page": 1, "date": "2025-01-10", "movement": "123.45", "balance": "1123.45",
         "side": "credit", "type": "تحويل وارد",
         "desc": "التحويل للحساب من حساب عبد الله سالم فهد الشمري", "kind": "txn"},
        {"page": 2, "date": "2025-02-12", "movement": "234.56", "balance": "888.89",
         "side": "debit", "type": "تحويل صادر",
         "desc": "التحويل من الحساب الى حساب عبدالله سالم فهد الشمري", "kind": "txn"},
        {"page": 3, "date": "2025-03-14", "movement": "345.67", "balance": "543.22",
         "side": "debit", "type": "تحويل صادر",
         "desc": "التحويل من الحساب الى حساب عبد الرحمن سالم فهد الشمري", "kind": "txn"},
        {"page": 4, "date": "2025-04-16", "movement": "456.78", "balance": "86.44",
         "side": "debit", "type": "تحويل صادر",
         "desc": "التحويل من الحساب الى حساب خالد ناصر الشمري", "kind": "txn"},
    ]
    trace: list[dict] = []
    tools = {t.name: t for t in make_qa_tools(rows, trace=trace)}
    res_count = tools["count_movements"].invoke({"keyword": "عبدالله سالم الشمري"})
    assert "العدد = 2 حركة" in res_count
    assert trace[-1]["row_nos"] == [1, 2]

    res_sum = tools["sum_movements"].invoke({"keyword": "عبد الله سالم الشمري", "tx_type": "تحويل صادر"})
    assert "234.56" in res_sum and "عدد الحركات = 1" in res_sum

    res_search = tools["search_rows"].invoke({"keyword": "عبدالله سالم الشمري"})
    assert "2 حركة مطابقة" in res_search


def test_movement_extremes_returns_min_max_ties_and_narrow_trace():
    """أداةُ movement_extremes تحسب أكبر/أقل حركة بالفلاتر وتُسجّل الفائزين فقط في الأثر."""
    pytest.importorskip("langchain_core")
    from statement_qa.qa_tools import make_qa_tools

    rows = [
        {"page": 1, "date": "", "movement": None, "balance": "6111.11",
         "side": "", "type": "", "desc": "الرصيد الافتتاحي", "kind": "opening"},
        {"page": 1, "date": "2025-01-05", "movement": "43.77", "balance": "6154.88",
         "side": "credit", "type": "تحويل وارد", "desc": "تحويل وارد 1", "kind": "txn"},
        {"page": 1, "date": "2025-01-06", "movement": "871.13", "balance": "5283.75",
         "side": "debit", "type": "سحب صراف آلي", "desc": "سحب صراف", "kind": "txn"},
        {"page": 2, "date": "2025-02-01", "movement": "43.77", "balance": "5327.52",
         "side": "credit", "type": "تحويل وارد", "desc": "تحويل وارد 2", "kind": "txn"},
        {"page": 2, "date": "2025-02-02", "movement": "913.41", "balance": "6240.93",
         "side": "credit", "type": "تحويل وارد", "desc": "تحويل وارد 3", "kind": "txn"},
    ]
    trace: list[dict] = []
    tools = {t.name: t for t in make_qa_tools(rows, trace=trace)}

    out_min = tools["movement_extremes"].invoke({"tx_type": "تحويل وارد", "which": "أقل"})
    assert "أقل حركة = 43.77" in out_min and "تعادلٌ في 2 حركات" in out_min
    assert trace[-1]["row_nos"] == [2, 4]

    out_max = tools["movement_extremes"].invoke({"side": "دائن", "which": "max"})
    assert "أكبر حركة = 913.41" in out_max and "أقل حركة" not in out_max
    assert trace[-1]["row_nos"] == [5]

    out_both = tools["movement_extremes"].invoke({"date_from": "2025-02-01", "date_to": "2025-02-28"})
    assert "أكبر حركة = 913.41" in out_both and "أقل حركة = 43.77" in out_both
    assert trace[-1]["row_nos"] == [5, 4]

    with pytest.raises(ValueError, match="which"):
        tools["movement_extremes"].invoke({"which": "invalid"})


def test_listing_only_evidence_defaults_to_cited_rows_and_folds_full_scan(public, monkeypatch):  # noqa: F811
    """عند اقتصار الوكيل على البحث (search_rows) مع استشهادٍ صريح، تُعرض الصفوفُ المستشهَد بها افتراضًا."""
    app, visitor = public
    sess = visitor()
    app.try_now(sess)
    _chat, _src, raw, _note = _answer(
        app, sess, monkeypatch,
        cited_row_ids=[7, 20],
        computed_row_nos=[2, 3, 4, 5, 6, 7, 8, 20, 30, 35],
        used_row_nos=[2, 3, 4, 5, 6, 7, 8, 20, 30, 35],
        tools_used=["search_rows"],
    )
    df = raw["value"]
    built = [int(n) for n, b in zip(df["#"], df[app.BUILT_COL]) if b]
    assert built == [7, 20]
    body, shown_note, toggle, _vis = app.evidence_panel(False, sess)
    assert body.count("<li>") == 2 and toggle["visible"] and "10 صفوف" in toggle["label"]
    assert "اعرض كل ما فحصه" in shown_note["value"]
    body_all, _all_note, *_ = app.evidence_panel(True, sess)
    assert body_all.count("<li>") == 10


def test_chunk_rows_does_not_flag_non_movement_rows_as_suspect():
    from statement_qa.chunking import chunk_rows

    rows = [
        {"page": 1, "row_no": 1, "kind": "txn", "side": "debit", "type": "سحب صراف آلي",
         "movement": "173.45", "balance": "239.43", "desc": "سحب مصطنع", "ok": False},
        {"page": 1, "row_no": 2, "kind": "txn", "side": "", "type": "",
         "movement": "0.00", "balance": "239.43", "desc": "سطر إجماليات", "ok": False},
    ]
    text = chunk_rows(rows)[0].text
    lines = text.splitlines()
    assert "[صف مشبوه — يحتاج مراجعة]" in lines[1]
    assert "صف 2: ليس حركة" in lines[2] and "مشبوه" not in lines[2]


def test_record_qa_row_stores_only_shown_evidence_and_clears_on_failure(public):  # noqa: F811
    from types import SimpleNamespace
    from statement_qa import ledger as L

    app, visitor = public
    sess = visitor()
    app.try_now(sess)
    res_narrow = SimpleNamespace(
        used_row_nos=[1, 2, 3], computed_row_nos=[2], cited_row_ids=[2],
        tools_used=["count_movements", "search_rows"], refused=False,
        tools_failed=False, ungrounded=False, citation_mode="typed",
    )
    app._record_qa_row(sess, res_narrow, "سؤال ضيق الأدلة", "جواب (صفحة 1، صف 2)")
    res_failed = SimpleNamespace(
        used_row_nos=[1, 2, 3], computed_row_nos=[2], cited_row_ids=[2],
        tools_used=["search_rows"], refused=True,
        tools_failed=True, ungrounded=False, citation_mode="prose",
    )
    app._record_qa_row(sess, res_failed, "سؤال تعذرت أدواته", "تعذّرت الأدوات")
    conn = L.read_ledger(app._ledger_ui.ledger_file(sess.home, app._ledger_key(sess)))
    try:
        rows_narrow = conn.execute(
            "SELECT v.row_no FROM qa_evidence e JOIN rows_verified v ON v.id = e.row_id "
            "JOIN qa q ON q.id = e.qa_id WHERE q.question = ? ORDER BY v.row_no",
            ("سؤال ضيق الأدلة",),
        ).fetchall()
        rows_failed = conn.execute(
            "SELECT v.row_no FROM qa_evidence e JOIN rows_verified v ON v.id = e.row_id "
            "JOIN qa q ON q.id = e.qa_id WHERE q.question = ?",
            ("سؤال تعذرت أدواته",),
        ).fetchall()
    finally:
        conn.close()
    assert [r[0] for r in rows_narrow] == [2]
    assert rows_failed == []


def test_to_xlsx_incomplete_date_label_is_accurate():
    from tools import to_xlsx

    assert "ليس ٨ خانات" in to_xlsx._DATE_STATUS_AR["incomplete"]
    assert "أقل من ٨ خانات" not in to_xlsx._DATE_STATUS_AR["incomplete"]
