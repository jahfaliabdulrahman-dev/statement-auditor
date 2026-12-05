"""Arabic RTL Gradio app — «دفتر الأستاذ» (light) / «السجل الليلي» (dark).

Design direction locked (2026-09-13, after research pass):
- Borrowings: Notion (warm minimalism, serif display), Stripe (weight-300
  elegance, hairline precision), IBM Carbon (structured data grids) — adapted
  to an archival Arabic palette: warm paper + deep ink + brass hairlines +
  emerald ink accents.
- Signature move: the verification seal (ختم التدقيق) echoing the bank's own
  branch stamp on the scanned pages; hairline «ledger rules» as the recurring
  material. KPI strip built as a ruled ledger table, not floating cards.
- Dark mode is designed independently: «السجل الليلي» (ink blue-black with
  warm paper text), never auto-inverted.

3 tabs (the layout the owner approved on 2026-10-31):
الكشف — two ways in (try the pre-read synthetic statement · read yours: file → key → read), then,
   once a statement is loaded, the KPI strip, the filters, the results table and the scanned pages.
اسأل — a full-width Chatbot over the Faiss retrieval + the deterministic LangChain
   tools (the model calls, it never computes), its evidence rows, and two downloads.
عن المشروع — architecture + privacy rule.

Gate compatibility: process_pdf output[0]=summary text and output[1]=table keep
their exact shape (tools/qa_gate.py depends on them).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from decimal import Decimal
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from pdf2image import convert_from_path, pdfinfo_from_path
from PIL import Image

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from statement_qa.chunking import chunk_rows
# **وعقدُ الصفوف من موضعه الواحد (قرارُ المالك 2026-10-07 · الخيار (أ) · مراجعة ٩٦):** الدالّةُ نفسُها
# التي يناديها سطرُ الأوامر — فلا يبني العقدَ مساران يفترقان صامتين.
from statement_qa.contract_rows import build_page_rows  # noqa: F401
from statement_qa.classify import annotate_types
from statement_qa.qa import scope_text as _scope_text_of      # **صيغةُ النطاق في موضعٍ واحد (R93-10)**
from statement_qa.qa_tools import COMPUTING_TOOLS
from statement_qa.retriever import build_index
from statement_qa.vlm_reader import (
    chain_derive, fill_missing_dates, read_rows_vlm, recover_anchor,
)
from statement_qa.bank_check import probe_bank
from statement_qa.era import fingerprint_pages, summarize_ar as summarize_era_ar
from statement_qa.render import (
    count_ar,
    ROW_COLUMNS,
    column_widths as render_column_widths,
    answer_refs as render_answer_refs,
    answer_text as render_answer_text,
    date_cell as render_date_cell,
    evidence_mode as render_evidence_mode,
    row_record as render_row_record,
    rows_for_refs as render_rows_for_refs,
)
from statement_qa.verification import (
    format_effects,
    verdicts_from_checks,
)
from statement_qa.code_hash import code_hash as _code_hash
from statement_qa.page_footers import printed_footers_from
from statement_qa.footer_oracle import (
    check_page_footer, delta_checkable, delta_status, page_diverged,
    page_totals, read_footer, try_page_reread,
)
from statement_qa.desc_reader import (
    continuation_for, merge_descriptions, read_page_descriptions,
    summarize_ar as summarize_desc_ar,
)
from statement_qa.intake import (
    blocked_message_ar, inspect_locally, plan, summary_ar as summarize_intake_ar,
)
from statement_qa.job_lock import JobBusyError, job_lock
from statement_qa import ledger as _ledger
from statement_qa.session import Session
from statement_qa import ledger_ui as _ledger_ui
from statement_qa import showcase as _showcase
from statement_qa.row_bands import analyze_page
from statement_qa.ordering import (
    adjacency, check_order, check_page_numbers, decide_order, footer_order,
    summarize_ar as summarize_order_ar,
    summarize_footer_order, summarize_page_numbers,
)

# **بياناتُ المستخدم خارج المستودع (R130 · قرارُ المالك):** الدفترُ والمحادثةُ والملفّاتُ في مجلّد
# بيانات المستخدم وحده؛ والمستودعُ يُقرأ ويُنشر ولا يحمل بياناتِ كشف. والمسارُ يُقرأ من
# `statement_qa.ledger.data_home()` (متغيّرُ بيئةٍ للتشغيل المعزول، ثمّ مجلّدُ التطبيق النظاميّ).
DATA_HOME = _ledger.data_home()

# قفل «مهمة واحدة» — نافذتان متزامنتان كانتا تخلطان النتائج والسجلات.
LOCK_PATH = DATA_HOME / "job.lock"


def _lock_path(sess) -> Path:
    """Per-session lock for ephemeral public sessions; global LOCK_PATH for local."""
    if isinstance(sess, Session) and sess.ephemeral:
        return sess.home / "job.lock"
    return LOCK_PATH

# **السطحُ: محلّيٌّ للمالك أو عامٌّ للزائر (المرحلة ١ · G3 البند ٣ · قرارُ المالك 2026-10-28):** على
# السطح العامّ تُقرأ الكشوفُ ويُسأل الوكيلُ **بمفتاح الزائر وحده**، ولا يُقرأ مفتاحُ التطبيق أبدًا.
# **والافتراضُ هو العامّ (فشلٌ مُغلَق):** السطحُ المحلّيُّ يُعلَن صراحةً بـ`RAJHI_SURFACE=local` في
# مشغّل المالك؛ فـ Space نسي المتغيّرَ يعمل عامًّا (يطلب مفتاحَ الزائر)، ولا يعمل محلّيًّا بمفتاح التطبيق.
SURFACE = "local" if os.environ.get("RAJHI_SURFACE", "").strip().lower() == "local" else "public"

# **عمرُ ملفّات الحافظة (R130-2):** `(التكرار، العمر)` بالثواني — كلَّ عشر دقائق يُحذف ما مضى عليه عشر ⇒
# الملفُّ يُحذف خلال عشرين دقيقةً من إنشائه على الأكثر. ويقرؤه نصُّ «قاعدة الخصوصية» فلا يكذب بعد تغييره.
DELETE_CACHE = (600, 600)

UPLOAD_NOTE_LOCAL = ("*نسخة تجريبية: كشوف الراجحي فقط · العيّنة قيد التوسع. "
                     "تُقرأ الصفحات عبر خدمة سحابية — لا ترفع كشفاً حقيقياً "
                     "إلا إن قبلت معالجته سحابياً.*")
UPLOAD_NOTE_PUBLIC = ("*كشوف الراجحي فقط. تُقرأ صفحاتُك سحابيًّا **بمفتاحك** — ارفع كشفًا إن قبلت ذلك. "
                      "وما ترفعه لجلستك وحدها ويُحذف بعدها (التفاصيل في «عن المشروع»).*")


def _new_session() -> Session:
    """جلسةٌ جديدةٌ بحسب السطح: العامّ مجلّدٌ مؤقّتٌ خاصٌّ بها، والمحلّيُّ مجلّدُ بيانات المالك."""
    return Session.local(DATA_HOME) if SURFACE == "local" else Session.public()


def _start_session():
    """`demo.load`: لكلّ زائرٍ جلستُه — تُكتب في `gr.State` فتعرفها Gradio وتحذفها بانتهاء الجلسة."""
    return _new_session()


def _end_session(sess) -> None:
    """`delete_callback` لحالة الجلسة: تناديه Gradio حين تحذف حالةَ الزائر (انتهاءُ جلسته)."""
    if isinstance(sess, Session):
        sess.close()


def _session(sess) -> Session:
    """جلسةُ الحدث — أو جلسةٌ جديدة إن لم تُنشئها الصفحة (نداءٌ مباشرٌ بلا `load`)، لا جلسةَ غيره أبدًا."""
    return sess if isinstance(sess, Session) and not sess.closed else _new_session()


def _read_key(api_key: str | None) -> str | None:
    """مفتاحُ النداءات المدفوعة لهذه القراءة — **يُحسم قبل أيّ عملٍ أو نداء.**

    العامّ: مفتاحُ الزائر وحده، وغيابُه خطأٌ مسمًّى ولا يُدفع شيء. المحلّيّ: مفتاحُ الزائر إن وُضع،
    وإلّا `None` فيقرأ الناقلُ مفتاحَ التطبيق (`api_key.resolve_key`) — المالكُ على جهازه.
    """
    key = (api_key or "").strip()
    if SURFACE == "public" and not key:
        raise gr.Error("ضع مفتاح OpenRouter الخاصّ بك أوّلًا — القراءةُ هنا بمفتاحك وحدَه، "
                       "ولا يُحفظ ولا يُسجَّل.")
    return key or None

# ————— بصمةُ الكود (R74-3 · مراجعة ٧٤ · أُوصي بها المدقّق قبل البروفة) —————
# **العلّةُ التي وُلدت منها:** الفحصُ الشامل يقيس **العمليةَ الجارية** لا الشجرة، وقد قاس فعلًا كودًا
# عمرُه اثنا عشر يومًا وأعلن نجاحًا (٢٠٢٦-٠٩-٢٦)، ثمّ قاس كودًا مُصلَحًا وأعلن فشلًا — والحكمُ واحد:
# **رقمٌ على كودٍ مجهول ليس رقمًا.** فتُكتب البصمةُ عند الإقلاع، ويقابلها `tools/qa_gate.py` بـ`HEAD`
# ويرفض النتيجةَ إن اختلفت (فشلٌ مُغلَق لا تحذير).
CODE_STAMP_PATH = Path(__file__).resolve().parent / "data" / ".app-code.json"


def _write_code_stamp() -> dict:
    """يُكتب مرّةً عند الإقلاع: `{pid, sha, code_hash, started}` — وبلا git أو بلا كتابةٍ يُعلَن `unknown` ولا يُخمَّن.

    **`code_hash` هو ما يحكم (R77-4):** بصمةُ محتوى `app.py` + `src/**` — فوثيقةٌ تهبط وحدَها لا تُبطل
    الختمَ ولا تُلزم بإعادة تشغيل. و`sha` يبقى **للعلم**.
    """
    import datetime as _dt
    import subprocess

    sha = "unknown"
    try:
        sha = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001 — بصمةٌ غائبةٌ تُعلَن ولا تُسقط التطبيق
        pass
    try:
        code_hash = _code_hash()
    except Exception:  # noqa: BLE001 — قراءةُ ملفّاتٍ تعذّرت ⇒ `unknown` تُعلَن
        code_hash = "unknown"
    stamp = {"pid": os.getpid(), "sha": sha, "code_hash": code_hash,
             "started": _dt.datetime.now().isoformat(timespec="seconds")}
    try:
        CODE_STAMP_PATH.parent.mkdir(parents=True, exist_ok=True)
        CODE_STAMP_PATH.write_text(json.dumps(stamp, ensure_ascii=False), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass
    return stamp


# **R78-1 (مراجعة ٧٨) — والكتابةُ عند الاستيراد كانت تُبطل البصمةَ من أصلها:** كانت `_write_code_stamp()`
# تُنادى هنا في مستوى الوحدة، فأيُّ مستورِدٍ لـ`app` **يُعيد كتابةَ البصمة بمعرّف عمليّته هو**؛ وخطوةُ
# الوحدة في `qa_gate --full` تستورد `app` **قبل** فحص النهاية-إلى-النهاية ⇒ الفحصُ يقرأ بصمةً كتبها من
# كود الشجرة بنفسه ⇒ **لا رفضَ لكودٍ قديم أبدًا** (البصمةُ كانت تُوقّع على نفسها).
# ⇒ **والكتابةُ الآن في إقلاع الخادم وحدَه** — انظر `__main__` في آخر الملفّ؛ والفحصُ يقابل `pid`
# البصمة بمستمع ٧٨٦٠ فلا تكفي بصمةٌ من عمليةٍ أخرى. والاسمُ يبقى معلنًا هنا (وهو غيرُ مستعملٍ اليوم)
# فيُقرأ العقدُ من موضعه: **الاستيرادُ لا يكتب بصمة.**
APP_CODE_STAMP: dict | None = None

# ————— الهوية اللونية —————
PAPER = "#F7F2E9"
PAPER_CARD = "#FFFDF8"
PAPER_DEEP = "#F1EADC"
INK = "#191713"
INK_SUB = "#6B6355"
BRASS = "#A98A4A"
EMERALD = "#0E6B57"
EMERALD_DEEP = "#0A5344"
HAIRLINE = "#E6DCC8"
WARN = "#B4503C"
# dark — السجل الليلي
NIGHT = "#14161C"
NIGHT_CARD = "#1B1E26"
NIGHT_DEEP = "#171A21"
NIGHT_TEXT = "#EDE6D6"
NIGHT_SUB = "#9A927F"
NIGHT_HAIR = "#2A2E39"
NIGHT_EMERALD = "#3FA98C"

RTL_CSS = """
/* ————— طبقات RTL (وصفة مُجرَّبة) ————— */
.gradio-container { direction: rtl; }
.gradio-container .block[dir="ltr"] { direction: rtl; }
/* وGradio تختم عنوانَ كلّ مكوّنٍ غيرِ rtl بـdir="ltr" (وFile لا خيارَ rtl له) ⇒ عنوانٌ مختلطٌ يُعرض مقلوبًا:
   «(OpenRouter) ٢. مفتاحك» · «(PDF) ١. ملفّ الكشف» (مقيس 2026-10-31). فالعنوانُ عربيٌّ في كلّ مكوّن. */
.gradio-container [data-testid="block-label"][dir="ltr"],
.gradio-container [data-testid="block-info"][dir="ltr"] { direction: rtl; }
/* واسمُ الملفّ تقسمه Gradio عنصرين في صفٍّ مرن (الاسم · الامتداد) ⇒ في RTL يسبق الامتدادُ الاسمَ: «pdf.statement_showcase»
   (البروفةُ الحيّة 2026-10-31). والأسماءُ لاتينيّة: الصفُّ من اليسار، ويبقى في طرف الخليّة الأيمن كباقي الجدول. */
.gradio-container td.filename { direction: ltr; justify-content: flex-end; }
/* وأيقونةُ العنوان تُبعَد عن نصّه بهامشٍ أيمنَ فيزيائيّ ⇒ بعد القلب يقع الهامشُ خارجها وتلتصق بالرقم: هامشٌ منطقيّ */
.gradio-container [data-testid="block-label"][dir="ltr"] > span { margin: 0; margin-inline-end: var(--size-2); }
/* عرضُ الصفحة: Gradio تقيّده بقفزاتٍ على عرض النافذة (…١٥٣٦ ثمّ ١٩٢٠) ⇒ على شاشة ١٩٢٠ يكفي ظهورُ شريط التمرير
   (طيُّ قسمٍ أو فتحُه) لتقفز الصفحةُ من ملءِ العرض إلى ١٥٣٦ بحواف (مقيس 2026-10-31). فتُطفأ القفزاتُ بخيار المكتبة
   (`fill_width=True`) ويُوضع سقفٌ واحدٌ مرن هنا على صنف التطبيق الموثَّق: العرضُ لا يتبع شريطَ التمرير. */
.gradio-container { width: 100%; max-width: 1536px !important; margin-inline: auto !important; }
.gradio-container label.float { left: auto !important; right: 6px !important; }
footer { direction: ltr; }

/* ————— البطل (hero) والختم ————— */
.hero { display: flex; align-items: center; justify-content: space-between; gap: 18px;
        border: 1px solid var(--border-color-primary); border-radius: 12px;
        background: var(--background-fill-primary); padding: 16px 22px; }
.hero h1 { font-family: 'Noto Naskh Arabic', serif !important; font-weight: 700; text-align: right;
           font-size: 1.7rem; line-height: 1.3; margin: 0 0 4px; }
.hero .sub { color: var(--body-text-color-subdued); font-size: .95rem; }
.seal { flex: none; width: 72px; height: 72px; opacity: .95; }
@media (max-width: 640px) { .seal { display: none; } .hero h1 { font-size: 1.35rem; } }

/* ————— الطريقان: «جرّب» و«اقرأ كشفك» ————— */
.start-card { border: 1px solid var(--border-color-primary); border-radius: 12px;
              padding: 14px 16px !important; background: var(--background-fill-primary); }
.start-card h3 { margin: 0 0 4px !important; font-family: 'Noto Naskh Arabic', serif; }
.start-card.try { border-color: var(--color-accent); justify-content: space-between; }
.start-card.try button { flex: 0 0 auto !important; }
/* الصفُّ الأخير في «اقرأ كشفك» على أرض البطاقة، وعناصرُه على حافّته السفلى ⇒ زرُّ القراءة بمحاذاة «جرّب الآن»
   (البطاقتان بارتفاعٍ واحد) حتى حين يلتفّ نصُّ الخانة سطرين (مقيس على ١٤٤٠: التوسيطُ رفعه ١٠ بكسل) */
.start-card .start-actions { margin-top: auto; align-items: flex-end; }
/* منطقةُ الإسقاط بإطارٍ متقطّع يقول «أسقط هنا»، ويكتمل لونُه حين يمرّ المؤشّر */
#file-panel { border: 1.5px dashed color-mix(in srgb, var(--color-accent) 55%, transparent) !important;
              border-radius: 10px !important; }
#file-panel:hover { border-color: var(--color-accent) !important; }
/* المفتاحُ لاتينيّ: يُكتب ويُعرض مثالُه من اليسار */
#key-in input { direction: ltr; text-align: left; }

/* ————— شريط المؤشرات (جدول دفاتر مُسطَّر) ————— */
.ledger-kpi { display: grid; grid-template-columns: repeat(4, 1fr);
              border: 1px solid var(--border-color-primary); border-radius: 12px;
              overflow: hidden; background: var(--background-fill-primary); }
.ledger-kpi .cell { padding: 18px 20px 14px; }
.ledger-kpi .cell + .cell { border-inline-start: 1px solid var(--border-color-primary); }
.ledger-kpi .num { font-size: 1.75rem; font-weight: 600;
                   font-variant-numeric: tabular-nums; letter-spacing: .3px; }
.ledger-kpi .cap { margin-top: 2px; font-size: .8rem; color: var(--body-text-color-subdued); }
.ledger-kpi .cap::before { content: "— "; color: #A98A4A; }
.ledger-kpi .ok .num { color: var(--color-accent); }
.ledger-kpi .warn .num { color: #B4503C; }

/* ————— شريط الحالة ————— */
/* elem_classes lands on BOTH the block wrapper and the inner prose element —
   scope the border to the wrapper and the dot to the inner prose only
   (otherwise the dot and dashed frame render twice). */
.ticker.block { border: 1px dashed #C9BFA6; border-radius: 10px;
                padding: 14px 18px !important; }
.ticker.prose { border: none !important; padding: 0 !important;
                background: transparent; line-height: 1.7;
                display: flex; align-items: baseline; gap: 2px; }   /* النقطةُ على سطر النصّ */
.ticker.prose::before { content: "●"; color: var(--color-accent); font-size: .72rem;
                        margin-inline-end: 8px; }
.ticker p { margin: 0 !important; }
/* أثناء القراءة يغطّي شريطُ التقدّم الخانةَ بطبقةٍ شفّافة فيظهر النصُّ القديمُ باهتًا تحته
   (ملاحظةُ المالك 2026-12-02) ⇒ يُخفى النصُّ ما دام المتتبّعُ ظاهرًا. */
.ticker.block:has(> [data-testid="status-tracker"]:not(.hide)) .ticker.prose { visibility: hidden; }
/* **شهادةُ القراءة** (عنوانٌ وقائمة) لا سطرَ حالة: تُعرض كتلةً لا صفًّا، وبلا النقطة. */
.ticker.prose:has(h3) { display: block; }
.ticker.prose:has(h3)::before { content: none; }
.ticker h3 { margin: 0 0 6px !important; font-size: 1.15rem; }
.ticker ul { margin: 0 !important; padding-inline-start: 1.2em; }
.ticker details { margin-top: 10px; font-size: .85rem; opacity: .85; }
.ticker summary { cursor: pointer; color: var(--color-accent); }

/* ————— الخصوصية: سطرٌ صغيرٌ في الأعلى ————— */
.privacy-bar { align-items: center !important; gap: 8px !important; margin: -4px 0 4px; }
.privacy-text, .privacy-text p { font-size: .88rem !important; margin: 0 !important; opacity: .85; }
.privacy-btn { font-size: .8rem !important; }

.again-btn { align-self: flex-start; width: auto !important; flex: 0 0 auto !important; }
.table-badge, .table-badge p { margin: 0 !important; font-size: .88rem; }
.swipe-hint { display: none; }
@media (max-width: 700px) { .swipe-hint { display: block; } .swipe-hint p { margin: 0 !important; font-size: .82rem; opacity: .75; } }

/* ————— «يحتاج نظرتك» (المرحلة ٢) ————— */
.needs-look-card { border: 1px solid var(--border-color-primary) !important;
                   border-inline-start: 4px solid #B4503C !important; border-radius: 12px !important;
                   padding: 12px 16px !important; background: var(--background-fill-primary) !important; }
.needs-look h3 { margin: 0 0 6px; font-size: 1rem; }
.needs-look ul { margin: 0; padding-inline-start: 1.2em; display: grid; gap: 6px; }
.needs-look small { display: block; opacity: .75; font-size: .82rem; }
.needs-look .num { direction: ltr; unicode-bidi: isolate; font-variant-numeric: tabular-nums; }
.needs-look .more { margin: 6px 0 0; font-size: .85rem; opacity: .8; }
.needs-look-card > div, .needs-look-card .block, .needs-look-card .html-container { background: transparent !important;
                   border: 0 !important; padding: 0 !important; }
.look-btn { align-self: flex-start; width: auto !important; flex: 0 0 auto !important; margin-top: 10px;
            background: transparent !important; border: 1px solid var(--color-accent) !important;
            color: var(--color-accent) !important; }
.filter-clear { align-self: flex-end !important; height: auto !important; max-height: 42px; margin-bottom: 4px; }
/* ————— القوائم المنسدلة (ملاحظتا التجربة الحقيقية 2026-12-05) ————— */
.gradio-container .options:has(> .option-list[role="listbox"]),
.gradio-container .options:has(> .option-list[role="listbox"]) .option-list {
  max-height: 260px !important;
}
.gradio-container .wrap-inner:has(> .secondary-wrap input[role="combobox"]) > .icon-wrap {
  right: auto !important;
  left: var(--size-3) !important;
}
.gradio-container .secondary-wrap:has(> input[role="combobox"]) {
  padding-inline-end: var(--size-8) !important;
}
/* الأرقامُ لا تنكسر في منتصفها (مراجعةُ Gemini 2026-12-03 · مقيس: 2,557.4/8 و«الصفح/ة»): للجدول عرضٌ أدنى
   تُقرأ فيه كلُّ الخلايا، وإن ضاق صندوقُه (حاسبٌ ١٢٨٠) يُمرَّر أفقيًّا داخله بدل أن يكسر الأرقام. */
.ledger-table .table-container { overflow-x: auto !important; }
.ledger-table .table-wrap { min-width: 820px; }
/* **سببٌ مرجَّحٌ للملاحظة ٣ (النزول لأسفل الصفحة):** الجدولُ يمرّر صفوفَه داخله، فما دام المؤشّرُ فوقه تذهب عجلةُ
   الفأرة إلى صفوفه لا إلى الصفحة — وفي كشفٍ طويل يبدو ذلك «توقّفًا». فلا يتجاوز الجدولُ ستّين بالمئة من ارتفاع
   الشاشة، ويبقى حولَه دائمًا ما يمرّر الصفحة (وبجانبه المحادثة على الحاسب). */
.ledger-table .virtual-table-viewport { max-height: min(520px, 60vh) !important; }
/* الجوال: الجدولُ بعرضٍ يُقرأ ويُمرَّر أفقيًّا داخل صندوقه، والمؤشّراتُ في صفّين (كانت الرابعةُ تُقصّ) */
@media (max-width: 700px) {
  /* العرضُ الأدنى نفسُه (820) يكفي على الجوال بلا التفاف (مقيس عند 390 و414) ⇒ لا قاعدةَ أوسعَ هنا تُطيل السحب. */
  .ledger-kpi { grid-template-columns: repeat(2, 1fr); }
  .ledger-kpi .cell:nth-child(3) { border-inline-start: 0; }
  .ledger-kpi .cell:nth-child(n+3) { border-top: 1px solid var(--border-color-primary); }
  .pane { padding: 8px !important; }
}
/* الجدولُ بجانب المحادثة: خطٌّ أصغرُ قليلًا فتتّسع الأرقامُ في خلاياها */
.ledger-table .body-cell, .ledger-table .header-cell { font-size: .84rem; }

/* ————— الأدلّة قائمةً مضغوطة بجانب المحادثة ————— */
.evidence-list { margin: 4px 0 0; padding-inline-start: 1.3em; display: grid; gap: 4px; font-size: .86rem;
                 max-height: 260px; overflow: auto; }
.evidence-list .num, .evidence-list .amt { direction: ltr; unicode-bidi: isolate; font-variant-numeric: tabular-nums; }
.evidence-list .amt { white-space: nowrap; font-weight: 600; }
.evidence-list .amt.in { color: var(--color-accent); }
.evidence-list .cited { color: var(--color-accent); font-weight: 700; }
.evidence-list .flag { color: #B4503C; }

/* ————— الكشف والمحادثة جنبًا إلى جنب ————— */
.workbench { align-items: flex-start !important; gap: 16px !important; }
.pane { border: 1px solid var(--border-color-primary); border-radius: 12px;
        padding: 12px !important; background: var(--background-fill-primary); }
.pane-title h3 { margin: 0 !important; font-size: 1.05rem; }
/* المحادثةُ تبقى في النظر وأنت تمرّر الجدول الطويل (حاسب) */
@media (min-width: 1000px) { .pane-chat { position: sticky; top: 8px; } }
.downloads { gap: 8px !important; }
.downloads button { flex: 0 0 auto !important; width: auto !important; }

/* تذييلُ Gradio («Use via API · Built with Gradio») ليس جزءًا من المنتج. */
footer { display: none !important; }

/* ————— الجدول ————— */
.ledger-table table { font-variant-numeric: tabular-nums; }
.ledger-table thead th { background: var(--background-fill-secondary) !important;
                         color: var(--body-text-color-subdued) !important;
                         font-weight: 600 !important; }

/* ————— المحادثة ————— */
#chat-surface { border: 1px solid var(--border-color-primary); border-radius: 12px;
                overflow: hidden; }
/* نصُّ المحادثة الفارغة لا يلامس حدَّها (قِيس على الجوال: يلتصق بالحافة اليمنى) */
#chat-surface .placeholder { padding-inline: 16px; }

/* ————— شارة الملف: زر الإكس لا يعلو شريحة العنوان ————— */
#file-panel .icon-button-wrapper.top-panel {
    left: 6px !important; right: auto !important;
    top: 8px !important;
}

/* الوضع الليلي: ترطيب الإبر — لا انقلاب آلي */
@media (prefers-color-scheme: dark) {
  .ticker.block { border-color: #3A4050; }
  .ledger-kpi .warn .num { color: #C96A57; }
}
"""

ARABIC_FONT = gr.themes.GoogleFont("IBM Plex Sans Arabic",
                                   weights=(400, 500, 600, 700))
MONO_FONT = gr.themes.GoogleFont("JetBrains Mono", weights=(400, 500))

THEME = gr.themes.Soft(
    primary_hue="emerald",
    neutral_hue="stone",
    radius_size="sm",
    spacing_size="md",
    font=ARABIC_FONT,
    font_mono=MONO_FONT,
)
THEME.set(
    # light — دفتر الأستاذ (ورق دافئ + حبر)
    body_background_fill=PAPER,
    body_text_color=INK,
    body_text_color_subdued=INK_SUB,
    background_fill_primary=PAPER_CARD,
    background_fill_secondary=PAPER_DEEP,
    block_background_fill=PAPER_CARD,
    block_border_color=HAIRLINE,
    block_label_text_color=INK_SUB,
    block_title_text_color=INK,
    border_color_primary=HAIRLINE,
    input_background_fill=PAPER_CARD,
    input_border_color="#DDD2BB",
    button_primary_background_fill=EMERALD,
    button_primary_background_fill_hover=EMERALD_DEEP,
    button_primary_text_color=PAPER,
    button_secondary_background_fill=PAPER_CARD,
    button_secondary_text_color=INK,
    button_secondary_border_color="#C9BFA6",
    color_accent_soft="#E9F2EC",
    table_even_background_fill=PAPER_CARD,
    table_odd_background_fill="#FBF6EC",
    table_border_color=HAIRLINE,
    # dark — السجل الليلي (تصميم مستقل لا انقلاب)
    body_background_fill_dark=NIGHT,
    body_text_color_dark=NIGHT_TEXT,
    body_text_color_subdued_dark=NIGHT_SUB,
    background_fill_primary_dark=NIGHT_CARD,
    background_fill_secondary_dark=NIGHT_DEEP,
    block_background_fill_dark=NIGHT_CARD,
    block_border_color_dark=NIGHT_HAIR,
    block_label_text_color_dark=NIGHT_SUB,
    block_title_text_color_dark=NIGHT_TEXT,
    border_color_primary_dark=NIGHT_HAIR,
    input_background_fill_dark=NIGHT_DEEP,
    input_border_color_dark="#333845",
    button_primary_background_fill_dark=NIGHT_EMERALD,
    button_primary_background_fill_hover_dark="#46B795",
    button_primary_text_color_dark="#0F1216",
    button_secondary_background_fill_dark=NIGHT_CARD,
    button_secondary_text_color_dark=NIGHT_TEXT,
    button_secondary_border_color_dark="#3A4050",
    color_accent_soft_dark="#1E2A27",
    table_even_background_fill_dark=NIGHT_CARD,
    table_odd_background_fill_dark="#191C23",
    table_border_color_dark=NIGHT_HAIR,
    # عناوينُ الخانات نصٌّ هادئ لا رقعٌ ملوّنة (إعادةُ التصميم 2026-10-31)
    block_label_background_fill="transparent",
    block_label_background_fill_dark="transparent",
    block_label_border_width="0px",
)

HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Noto+Naskh+Arabic:wght@400;700&display=swap" rel="stylesheet">
"""

# **تمديدُ إطار Hugging Face Space بلا سقفِ الأربعِ قفزات (مقيس في Gradio 6.27.0 · `Blocks-lJbBDRH6.js`):**
# تعطّل المكتبةُ التمريرَ الداخليَّ للإطار (`SET_SCROLLING: false`) وتوقف دالّةُ `Ke()` إرسالَ الارتفاع
# نهائيًّا إذا زاد الارتفاعُ أكثرَ من أربع مرات متتالية (`consecutive_grows > 4`) — وهو ما يقع دائمًا عند
# قراءةِ كشفٍ طويلٍ ثمّ إظهار عمود النتائج (`loaded`)، ومع إخفاء `footer` تصبح `footer_height === 0`
# فيتجمّد ارتفاعُ الإطار عند نحو 1150px وتختفي أسفلُ الصفحة. نقيس قاعَ المحتوى بتعطيل `flexGrow`
# لحظيًا ثمّ إعادته ومسح `mo.takeRecords()` حتى لا ينشأ ارتدادُ تمدّدٍ لانهائيّ، ونرسل الارتفاع إلى `parentIFrame.size`.
IFRAME_RESIZE_JS = """() => {
  if (window.parent === window) return;
  const main = document.querySelector("main.contain");
  if (!main) return;
  let mo = null;
  let last = 0;
  let lastAt = 0;
  let sameRetries = 0;
  let raf = 0;
  let tries = 0;
  let timer = 0;
  const measure = () => {
    const root = main.firstElementChild;
    if (!root) return Math.ceil(main.getBoundingClientRect().bottom + window.scrollY) + 32;
    const prev = root.style.flexGrow;
    root.style.flexGrow = "0";
    const h = Math.ceil(root.getBoundingClientRect().bottom + window.scrollY) + 32;
    root.style.flexGrow = prev;
    if (mo) mo.takeRecords();
    return h;
  };
  const sync = () => {
    raf = 0;
    const p = window.parentIFrame;
    if (!p || typeof p.size !== "function") {
      if (!timer && tries < 60) {
        timer = setTimeout(() => {
          timer = 0;
          tries += 1;
          sync();
        }, 150);
      }
      return;
    }
    const h = measure();
    if (!(h > 0)) return;
    const now = Date.now();
    if (Math.abs(h - last) >= 2) {
      sameRetries = 0;
    } else if (h > window.innerHeight + 4 && now - lastAt > 250 && sameRetries < 3) {
      sameRetries += 1;
    } else {
      return;
    }
    last = h;
    lastAt = now;
    p.size(h);
  };
  const schedule = () => {
    if (!raf) raf = requestAnimationFrame(sync);
  };
  if (typeof MutationObserver === "function") {
    mo = new MutationObserver(schedule);
    mo.observe(main, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ["class", "hidden", "open"],
    });
  }
  if (typeof ResizeObserver === "function") {
    const ro = new ResizeObserver(schedule);
    ro.observe(main);
    if (main.firstElementChild) ro.observe(main.firstElementChild);
  }
  window.addEventListener("gradio:iframe-resizer-ready", schedule);
  document.addEventListener("load", schedule, true);
  window.addEventListener("resize", schedule);
  schedule();
}"""

HERO = """
<div class="hero">
  <div class="hero-text">
    <h1 lang="en" dir="ltr">Bayyino</h1>
    <div class="sub">يقرأ كشفَ الحساب الممسوح صفًّا صفًّا، ويراجع كلَّ رقمٍ بحساب الرصيد، ثمّ يجيب عن أسئلتك بأدواتٍ تحسب.</div>
  </div>
  <svg class="seal" viewBox="0 0 100 100" aria-hidden="true">
    <defs>
      <path id="sealArc" d="M 50,50 m -34,0 a 34,34 0 1,1 68,0 a 34,34 0 1,1 -68,0"/>
    </defs>
    <circle cx="50" cy="50" r="46.5" fill="none" stroke="#A98A4A" stroke-width="1.1"/>
    <circle cx="50" cy="50" r="40" fill="none" stroke="#A98A4A" stroke-width="0.55"/>
    <text font-size="7.6" fill="#A98A4A" letter-spacing="0.6">
      <textPath href="#sealArc" startOffset="25%" text-anchor="middle">السلسلة الرصيدية · حَكَم لا يخطئ</textPath>
    </text>
    <text x="50" y="54" text-anchor="middle" font-family="'Noto Naskh Arabic', serif" font-size="21" fill="#0E6B57">مُدقَّق</text>
    <text x="50" y="70" text-anchor="middle" font-size="8.5" fill="#6B6355">آلياً</text>
  </svg>
</div>
"""


def _money(v) -> str:
    """Decimal/None -> fixed 2dp display so halalas are always visible."""
    from statement_qa.money import money as _m   # **الموضعُ الواحد** (قِيس: كانت تسقط على نصّ)
    return _m(v)


def _kpi_html(n_rows: int, n_clean: int, n_susp: int, last_bal) -> str:
    cells = [
        ("حركة مقروءة", f"{n_rows}", ""),
        ("طابقت حسابَ الرصيد", f"{n_clean}", "ok"),
        ("تحتاج نظرتك", f"{n_susp}", "warn" if n_susp else ""),
        ("آخر رصيد (ر.س)", _money(last_bal) if last_bal is not None else "—", ""),
    ]
    inner = "".join(
        f'<div class="cell {cls}"><div class="num">{num}</div>'
        f'<div class="cap">{cap}</div></div>'
        for cap, num, cls in cells)
    return f'<div class="ledger-kpi">{inner}</div>'


def _kpi_of(rows: list[dict]) -> str:
    """بطاقاتُ الأرقام من صفوف العرض — **عدٌّ واحد** تقرؤه القراءةُ و«جرّب الآن» معًا."""
    # **سطرُ الإجماليات ليس «مشبوهًا» (ملاحظةُ المالك 2026-12-02):** لا فرقَ رصيدٍ فيه فليس حركة.
    n_susp = _n_suspect(rows)
    last_bal = next((r["balance"] for r in reversed(rows) if r["balance"] is not None), None)
    # **والعدُّ عدُّ الحركات — كشهادة القراءة فوقه** (مراجعةُ Gemini 2026-12-03): كانت البطاقةُ تقول «54 صفًّا ·
    # 53 نظيفًا · 1 مشبوه» تحت شهادةٍ تقول «53 حركة» ⇒ حسابٌ صحيحٌ لا يُفهم. الآن: حركات = مطابقة + تحتاج نظرتك.
    n_moves = sum(1 for r in rows if _is_movement(r))
    return _kpi_html(n_moves, n_moves - n_susp, n_susp, last_bal)


def _is_movement(r: dict) -> bool:
    """**تعريفٌ واحدٌ للحركة** تعدّ به البطاقاتُ و«يحتاج نظرتك» وشهادةُ القراءة (مراجعةُ Gemini، الجولة ٣):
    صفُّ حركةٍ (لا الرصيدُ الافتتاحيّ) وليس سطرَ إجماليّاتٍ أو صفًّا مكرّرًا (`render.is_non_movement`).
    فلا يخرج «المطابق» سالبًا ولا يزيد «تحتاج نظرتك» عن عدد الحركات لو خالف صفٌّ غيرُ حركةٍ السلسلة."""
    from statement_qa.render import is_non_movement   # noqa: PLC0415

    return r.get("kind", "txn") == "txn" and not is_non_movement(r)


def _n_suspect(rows: list[dict]) -> int:
    """حركاتٌ خالفت السلسلة (`_is_movement`)."""
    return sum(1 for r in rows if not r.get("ok") and _is_movement(r))

def _pages_ar(n: int) -> str:
    if n == 1:
        return "صفحة واحدة"
    if n == 2:
        return "صفحتان"
    return f"{n} صفحات" if 3 <= n <= 10 else f"{n} صفحة"


def reading_certificate(rows: list[dict], verdicts: dict, n_pages: int, details: str = "",
                        failed_pages=(), group_verified=(), lead: str = "") -> str:
    """**شهادةُ القراءة** — ما يحتاج المستخدمُ معرفتَه بلغته، والتفاصيلُ الفنّيةُ خلف «كيف تحقّقنا؟».

    **العِلّة (ملاحظةُ المالك 2026-12-02، الصورة الثانية):** كان يظهر بعد القراءة سطرٌ تقنيٌّ طويل (نداءات،
    كلفة، فاصلة عشرية، مقاييس الشكوك) لا يفهمه مستخدمٌ جديد ويُقرأ «عملًا غيرَ متقَن». **ولا يُحذف منه شيء:**
    النصُّ نفسُه كاملًا داخل `<details>` — فما تقرؤه الضوابطُ والمحاسبُ باقٍ بالحرف.
    """
    from statement_qa.render import is_non_movement   # noqa: PLC0415

    n_txn = sum(1 for r in rows if r.get("kind") == "txn" and not is_non_movement(r))
    proven = {int(p) for p, v in (verdicts or {}).items() if v == "ok"} | {int(p) for p in group_verified or ()}
    n_proven = min(len(proven), n_pages)
    n_susp = _n_suspect(rows)
    failed = sorted(failed_pages or ())
    clean = not failed and n_proven == n_pages and n_susp == 0
    head = ("### ✓ قرأنا كشفك وراجعنا كلَّ رقم" if clean
            else "### ⚠ قرأنا كشفك — وهذا ما يحتاج نظرتك")
    lines = [f"- **{_pages_ar(n_pages)} · {n_txn} حركة**"]
    if n_proven == n_pages:
        lines.append("- كلُّ صفحةٍ طابق مجموعُ حركاتها الإجماليَّ المطبوعَ أسفلها.")
    else:
        lines.append(f"- {n_proven} من {n_pages} صفحة طابقت إجمالياتِها المطبوعة؛ "
                     "والباقي معلَّمٌ في عمود «التحقق».")
    if n_susp == 0:
        lines.append("- لا صفَّ يحتاج نظرتك.")
    elif n_susp == 1:
        lines.append("- **صفٌّ واحد يحتاج نظرتك** — سببُه في «يحتاج نظرتك» أدناه.")
    else:
        lines.append(f"- **{n_susp} صفوف تحتاج نظرتك** — أسبابُها في «يحتاج نظرتك» أدناه.")
    if failed:
        lines.append("- تعذّرت قراءةُ الصفحات: " + "، ".join(str(p) for p in failed) + ".")
    lines.append("- اسأل عن أيّ مبلغٍ أو مجموعٍ في «اسأل عن كشفك» بجانب الجدول.")
    out = head + "\n\n" + (lead + "\n\n" if lead else "") + "\n".join(lines)
    if details:
        bullets = "\n".join(f"- {seg.strip()}" for seg in details.split(" • ") if seg.strip())
        out += ("\n\n<details><summary>كيف تحقّقنا؟ (التفاصيل الفنّية)</summary>\n\n"
                + bullets + "\n\n</details>")
    return out



def _date_cell(r: dict) -> str:
    """Date for the table/export: Gregorian `YYYY/MM/DD`; `*` = inherited.

    The printed cell may carry both calendars (hijri first) or separators —
    `contract_rows.normalize_date`, the one date reader, reads either;
    unparseable cells show as printed (never dropped).
    """
    return render_date_cell(r)


def _row_record(no: int, r: dict, verdicts: dict) -> dict:
    """Delegates to the tested pure implementation (statement_qa.render).

    Callers keep the same shape; the logic that decides the columns — including
    the new «التحقق» column, which is the page's oracle verdict — lives in the
    module the tests can reach (audit P1-5, P3-4).
    """
    return render_row_record(no, r, verdicts or {})


def _rows_df(rows: list[dict], verdicts: dict) -> pd.DataFrame:
    """جدولُ العرض: رقمُ الصفّ من `seq` (رقمُ العقد STATEMENT-WIDE) لا من ترتيب العرض (R130) —
    وترقيمُ العرض بالتسلسل كان يُزيح كلَّ اقتباسٍ بعد أوّل صفٍّ بلا رصيد."""
    return pd.DataFrame([_row_record(int(r.get("seq") or i), r, verdicts)
                         for i, r in enumerate(rows, start=1)])


def _row_iso(r: dict) -> str:
    """تاريخُ الصفّ الميلاديّ — `render.normalize_date` (لا قارئَ ثانٍ) وتُقبل الأقواسُ المطبوعة."""
    from statement_qa.contract_rows import normalize_date

    return normalize_date(r.get("date"))[0]


#: أعمدةُ الفلترة تطابق **مفاتيح `row_record`** — تُقابَل بها في ضابطٍ (`test_app_database_and_temp`)
#: لأنها قائمةٌ صريحة (لا اشتقاقَ وقتَ الاستيراد من صفٍّ وهميّ): إعادةُ تسميةِ عمودٍ تُسقط الضابط.
FILTER_COLUMNS: tuple[str, ...] = ("كل الأعمدة", "#", "الصفحة", "التاريخ", "الوصف",
                                   "النوع", "مدين", "دائن", "الرصيد", "الحالة", "التحقق")


def filter_rows(column: str = "", value: str = "",
                date_from: str = "", date_to: str = "", sess=None) -> pd.DataFrame:
    """فلترةُ الجدول **بعمودٍ مختار** (البند ٧) وبمدى تاريخٍ من/إلى (البند ٨) — خادميًّا.

    **العِلّة:** كان صندوقًا واحدًا يبحث في كلّ الأعمدة معًا، فطلبُ «النوع = سحب» يطابق أيضًا
    وصفًا فيه «سحب»؛ وصار العمودُ يُختار من قائمة، والقيمةُ تُطابَق فيه وحدَه. والصندوقُ القديم
    يبقى في القائمة باسم «كل الأعمدة» (سلوكُه السابق بالحرف). **والفلترةُ على السجلّ المعروض**
    (بعد التنسيق) لا على الصفّ الخام — فيُطابق ما تراه العين.
    **وحدُّ التاريخ المُعلَن:** صفٌّ بلا تاريخٍ مقروء يُستبعَد حين يُحدَّد مدى (لا يُخمَّن له تاريخ).
    **والجدولُ يُعاد مبنيًّا من النتيجة** فلا يُنسخ ما لم يُعرض (عطبُ النسخ الذي أُغلق قبل).
    """
    state = sess.state if isinstance(sess, Session) else {}
    rows = state.get("rows") or []
    verdicts = state.get("verdicts") or {}
    # **والرقمُ من `seq`** كسطح الجدول نفسه (R130) — وإلا اختلف ما يُفلتر عمّا يُعرض رقمُه.
    records = [(int(r.get("seq") or i), _row_record(int(r.get("seq") or i), r, verdicts))
               for i, r in enumerate(rows, start=1)]
    col = (column or "كل الأعمدة").strip()
    q = (value or "").strip()
    if (date_from or "").strip() and not _date_arg(date_from):
        _filter_warning(f"تاريخُ البداية «{date_from}» غيرُ مفهوم — اكتبه هكذا: 2013/11/01 أو 01/11/2013.")
    if (date_to or "").strip() and not _date_arg(date_to):
        _filter_warning(f"تاريخُ النهاية «{date_to}» غيرُ مفهوم — اكتبه هكذا: 2013/11/30 أو 30/11/2013.")
    df_from = _date_arg(date_from)
    df_to = _date_arg(date_to)

    out = []
    for (i, rec), r in zip(records, rows):
        if df_from or df_to:
            iso = _row_iso(r)
            if not iso:
                continue
            if (df_from and iso < df_from) or (df_to and iso > df_to):
                continue
        if q:
            if col and col != "كل الأعمدة":
                cell = str(rec.get(col, ""))
                if q.lower() not in cell.lower():
                    continue
            else:
                hay = " ".join(str(v) for v in rec.values()).lower()
                if q.lower() not in hay and q.lower() not in hay.replace(",", ""):
                    continue
        out.append(rec)
    # **والأعمدةُ تبقى حين لا مطابقة** (إصلاحُ مقعد المعيار P3): إطارٌ بلا أعمدة يُظهر جدولًا
    # بلا رؤوس فيُقرأ عطبًا، لا «صفرَ نتيجة».
    columns = list(_row_record(1, rows[0], verdicts).keys()) if rows else []
    return pd.DataFrame(out, columns=columns or None)


def _filter_warning(text: str) -> None:
    """رسالةُ فلترٍ غيرِ مفهوم **في الواجهة** (Gradio) بلا إسقاط الضابط إن نُودِيت خارج طلب."""
    try:
        gr.Warning(text)
    except Exception:                    # noqa: BLE001 — خارج سياق طلب Gradio لا قناةَ رسالة
        pass


#: يومٌ/شهرٌ/سنة كما يكتبه الناس (`1/11/2013` · `01-11-2013`) — يُعاد ترتيبُه فقط ثمّ يُقرأ بالقارئ الواحد.
_DMY = re.compile(r"^\s*(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})\s*$")
#: سنةٌ/شهرٌ/يوم بخاناتٍ مفردة (`2013/11/1`) — تُكمَّل أصفارُها فقط.
_YMD = re.compile(r"^\s*(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})\s*$")


def _date_arg(text: str) -> str:
    """تاريخُ فلترٍ **كتبه الزائر** → ISO أو `""`؛ ونصٌّ غيرُ مفهوم يعني «لا فلترَ زمنيّ» مع تنبيه.

    **العِلّة (ملاحظةُ المالك 2026-12-02 · مقيسة في المتصفّح):** منتقي التاريخ (`gr.DateTime`) كان يرفض
    بصمتٍ ما يكتبه الزائرُ بالشكل الذي يراه في الجدول (`2013/11/01`) — فلا يُرسَل شيءٌ ولا يتغيّر الجدول.
    فصارت الخانةُ نصًّا يقبل الأشكالَ الشائعة، **والقراءةُ تبقى بالقارئ الواحد** (`normalize_date`):
    هنا إعادةُ ترتيبٍ وتكميلُ أصفارٍ فقط، لا قارئٌ ثانٍ.
    """
    from statement_qa.contract_rows import normalize_date, to_ascii_digits

    raw = to_ascii_digits(str(text or "")).strip()
    if m := _DMY.match(raw):
        raw = f"{m.group(3)}/{int(m.group(2)):02d}/{int(m.group(1)):02d}"
    elif m := _YMD.match(raw):
        raw = f"{m.group(1)}/{int(m.group(2)):02d}/{int(m.group(3)):02d}"
    return normalize_date(raw)[0]


def statement_months(sess=None) -> list[str]:
    """أشهرُ الكشف بترتيبها (`YYYY/MM`) — لاختيار شهرٍ بنقرةٍ بدل التنقّل في منتقي التاريخ."""
    state = sess.state if isinstance(sess, Session) else {}
    months = sorted({iso[:7].replace("-", "/") for r in state.get("rows") or [] if (iso := _row_iso(r))})
    return months


def month_range(month: str) -> tuple[str, str]:
    """شهرٌ (`YYYY/MM`) ⇒ أوّلُ يومٍ وآخرُه بشكل الجدول (`YYYY/MM/DD`)؛ والفارغ ⇒ لا مدى."""
    import calendar

    m = re.match(r"^(\d{4})/(\d{2})$", (month or "").strip())
    if not m:
        return "", ""
    y, mo = int(m.group(1)), int(m.group(2))
    return f"{y}/{mo:02d}/01", f"{y}/{mo:02d}/{calendar.monthrange(y, mo)[1]:02d}"


# Hard limits on the browser path (what-if delta #7, audit P2-3). The
# interface has no checkpoint and no resume, so one long upload is hours of
# paid calls inside a single request that dies with the tab and takes every
# paid page with it. The cap is a ROUTING decision, not a limit of the
# engine: the full reader is tools/scale_slice.py (page checkpoints, cost
# ledger, fail-streak and budget gates). Numbers here are the measured ones:
# 100 pages ≈ 50 minutes ≈ $1.4; the fail streak of 5 is what stopped the
# real 402 outage instead of spinning for ~12 hours.
MAX_UI_PAGES = 100
MAX_UI_COST_USD = 3.0
FAIL_STREAK_LIMIT = 5


RENDER_DPI = 200      # مقاسُ الماسح المرجعي الذي عُويرت عليه بوابةُ الجودة (A4 ≈ 1654×2338)


class _PageImages(list):
    """صورُ الصفحات **مؤلَّمةً بعمر مهمّتها**: قائمةُ مساراتٍ تحمل `TemporaryDirectory` الذي تُنظَّف به.

    **العِلّة (R130-2 · خصوصيّة):** كان `mkdtemp` لصور كلّ قراءةٍ يبقى في مجلّد النظام إلى إعادة
    التشغيل (قِيس يوم الجلسة: ١٩٢٥ مجلّدًا · ٧٥٥MB). والآن المجلّدُ `TemporaryDirectory` **يُغلق في
    `finally`** بعد أن تُنسخ صورُ المعرض إلى حافظة Gradio بمكوّن المكتبة
    (`move_resource_to_block_cache`) — فلا منظّفَ يدويًّا ولا ملفًّا بعد المهمّة.
    والقائمةُ نفسُها تبقى متوافقةً مع الضوابط التي تستبدل `_pages_to_pngs` بقائمةٍ عاديّة (بلا `.close`).
    """

    def __init__(self, paths, tmp: "tempfile.TemporaryDirectory | None" = None):
        super().__init__(paths)
        self.tmp = tmp

    def close(self) -> None:
        if self.tmp is not None:
            self.tmp.cleanup()
            self.tmp = None


def _cache_path(sess, component, path) -> str:
    """مخرجٌ في حافظة Gradio (مكوّنُ المكتبة) قبل حذف مجلّد العمل — **نسخةٌ تخصّ الجلسة وتُحذف معها.**

    **ولماذا يُنسخ باسمٍ يحمل رمزَ الجلسة (المرحلة ١ · الشرط ٣):** الحافظةُ تعنون الملفَّ **بمحتواه واسمه**
    (`processing_utils.save_file_to_cache`: مجلّدٌ ببصمة المحتوى ثمّ الاسم) ⇒ زائران قرآ الكشفَ نفسَه
    كانا يتشاركان صورةَ الصفحة نفسَها، فيمحو حذفُ أحدهما صورةَ الآخر (قِيس في
    `tests/test_public_session.py`). فلكلّ جلسةٍ نسختُها، وتُسجَّل فيها فتُحذف معها وحدَها.
    """
    src = Path(path)
    own = src.with_name(f"{src.stem}-{sess.token}{src.suffix}")
    shutil.copyfile(src, own)
    return sess.keep(component.move_resource_to_block_cache(str(own)))


def _pages_to_pngs(pdf_path: str, dpi: int = RENDER_DPI):
    try:
        n_pages = int(pdfinfo_from_path(pdf_path).get("Pages") or 0)
    except Exception:
        n_pages = 0        # fail open: a broken pdfinfo never blocks a run
    if n_pages > MAX_UI_PAGES:
        raise gr.Error(
            f"الملف {n_pages} صفحة — والحد على هذا المسار {MAX_UI_PAGES} صفحة "
            f"لكل تشغيل من المتصفح: لا نقاط حفظ ولا استئناف هنا، وانقطاع "
            f"الطلب يُهدر كل ما دُفع. للملفات الكبيرة استخدم أداة سطر الأوامر "
            f"(نقاط حفظ + دفتر كلفة + حواجز توقف):\n"
            f"python3 tools/scale_slice.py --first 1 --count {n_pages} "
            f"--out data/local_sample/slice_{n_pages}p --max-cost 12"
        )
    outdir = tempfile.TemporaryDirectory(prefix="rajhi_pages_")
    paths = convert_from_path(pdf_path, dpi=dpi)
    out = []
    for i, img in enumerate(paths, start=1):
        p = Path(outdir.name) / f"pg-{i:02d}.png"
        img.save(p)
        out.append(str(p))
    return _PageImages(out, outdir)


def _local_checks(pages: list[str]):
    """(gate_fn, kind_fn): طبقتا فحص ما قبل القراءة المجانيتان (`statement_qa.intake`).

    البوابةُ تُحمَّل مرّةً واحدة، **وفشلُ تحميلها يوقف التشغيل** بجملةٍ واضحة: تشغيلٌ بلا بوابة
    هو بالضبط ما يُراد منعه (درسُ `tools/scale_slice.py`: استيرادٌ أخفق بصمتٍ فمرّت صفحةٌ فارغة
    إلى استدعاءٍ مدفوع). ولم يُدفع شيءٌ بعد.
    """
    try:
        root = str(Path(__file__).resolve().parent)
        if root not in sys.path:
            sys.path.insert(0, root)
        from tools.page_gate import check_page, modal_page_size  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        raise gr.Error(f"تعذّر تحميل فحص جودة الصفحات ({type(e).__name__}) — "
                       f"لم تبدأ القراءة ولم يُدفع شيء.")
    modal = modal_page_size([{"size": list(Image.open(p).size)} for p in pages]) \
        if pages else None

    def gate_fn(p):
        return check_page(Path(p), modal_size=modal)

    def kind_fn(p):
        return analyze_page(np.asarray(Image.open(p).convert("L")), RENDER_DPI).kind

    return gate_fn, kind_fn


def _own_sums(order: list[int], raw_by_pg: dict[int, list]) -> dict[int, tuple]:
    """حركاتُ كلّ صفحةٍ (مدين، دائن) مشتقّةً بالسلسلة **على هذا الترتيب** — مجّانًا، لقياس التجاور."""
    own: dict[int, tuple] = {}
    prev = None
    for pg in order:
        if pg not in raw_by_pg:
            continue
        t = page_totals(chain_derive(raw_by_pg[pg], prev_balance=prev))
        own[pg] = (t["debits"], t["credits"])
        if t["balance"] is not None:
            prev = t["balance"]
    return own


def _page_descriptions(path: str, next_path: str | None, stats: dict,
                       api_key: str | None = None):
    """(بياناتُ صفوف الصفحة من عمود البيان، هل لُصقت تكملة؟) — استدعاءٌ واحد (statement_qa.desc_reader)."""
    img = Image.open(path).convert("RGB")
    pb = analyze_page(np.asarray(img.convert("L")), RENDER_DPI)
    if not pb.bands:
        raise ValueError("لا صفوف في شكل الصفحة")
    cont = None
    if next_path:
        nimg = Image.open(next_path).convert("RGB")
        cont = continuation_for(pb, analyze_page(np.asarray(nimg.convert("L")), RENDER_DPI), nimg)
    return read_page_descriptions(img, pb, cont, stats, api_key=api_key), cont is not None


def _desc_pass(order: list[int], pages: list[str], all_rows: list[dict],
               pairs: dict, charge, over_budget, api_key: str | None = None) -> dict:
    """البيانُ لكلّ صفحة من عمود البيان، والأرقامُ لا تُمسّ.

    التكملةُ تُلصق بالصفّ الأخير **فقط** حين يُثبت الحسابُ أن الصفحةَ التالية في الترتيب الحقيقي
    هي الورقةُ التالية فعلًا (`adjacent`). وأيُّ فشلٍ يُبقي بيانَ قراءة الصفحة ويُسمّى — لا يُسقط التشغيل.
    """
    rep = {"merged": [], "stitched": 0, "failed": [], "unaligned": [], "skipped": []}
    for i, pg in enumerate(order):
        rows = [r for r in all_rows if r["page"] == pg]
        if not rows:
            continue                     # صفحةٌ لم تُقرأ أرقامُها: لا بيانَ يُدفع لها
        if over_budget():
            rep["skipped"] = [p for p in order[i:] if any(r["page"] == p for r in all_rows)]
            break
        nxt = order[i + 1] if i + 1 < len(order) else None
        nxt_path = pages[nxt - 1] if nxt and pairs.get((pg, nxt)) == "adjacent" else None
        st: dict = {}
        try:
            descs, stitched = _page_descriptions(pages[pg - 1], nxt_path, st, api_key=api_key)
        except Exception:  # noqa: BLE001
            rep["failed"].append(pg)
            continue
        finally:
            charge(st)
        if merge_descriptions(rows, descs):
            rep["merged"].append(pg)
            rep["stitched"] += int(stitched)
        else:
            rep["unaligned"].append(pg)
    return rep


def process_pdf(pdf_path: str, skip_rejected: bool = False, api_key: str = "",
                sess=None, progress=gr.Progress()):
    """Tab 1 handler — single-job lock → read all pages → chain-audit →
    footer oracle + era/order checks → chunks+index → **قاعدةُ الكشف تُكتب تلقائيًّا**.

    Cross-page continuity: each page receives the previous page's closing
    balance. A page whose FIRST row is a real transaction (delta == printed
    amount) keeps its movement — scan boundaries never swallow operations.

    Guarded by the single-job lock (what-if delta #3): a second concurrent
    run gets a clear Arabic message instead of interleaving with this one.

    **وخانةُ «المتابعة باستبعاد الصفحات المرفوضة» (R131-7):** تعود بقيمتها التصميميّة `False` —
    صفحةٌ مرفوضةٌ واحدة **توقف** القراءةَ ولا يُدفع شيء، والرسالةُ تقول ما حدث. وتُعلَّم الخانة
    فيُقرأ ما عداها وتُسمّى المستبعَدة. **فلا دفعَ إلا بفعلٍ صريح من العميل** (وهو ما طلبته
    المراجعة ١٣٠: «تُصلَح الإشارةُ لا القيمة»).
    """
    if not pdf_path:
        raise gr.Error("ارفع ملف PDF أولاً ثم اضغط «قراءة الكشف».")
    sess = _session(sess)
    # **والملفُّ المرفوعُ لا يُحذف مع الجلسة — حدٌّ مُعلَن:** مسارُ الرفع في Gradio ببصمة المحتوى
    # (`route_utils.upload_fn`) ⇒ زائران رفعا الكشفَ نفسَه يتشاركان نسخةً واحدة، وحذفُها مع جلسة
    # أحدهما يمحوها من تحت الآخر. فتحذفها المكتبةُ بعمرها (`DELETE_CACHE`: عشرُ دقائق، تُفحص كلَّ عشر)
    # — وهو ما يُقال في «قاعدة الخصوصية».
    try:
        with job_lock(_lock_path(sess)):
            return (*_process_pdf_locked(sess, pdf_path, progress,
                                         skip_rejected=bool(skip_rejected), api_key=api_key),
                    sess)
    except JobBusyError:
        raise gr.Error("يوجد تشغيل جارٍ الآن (نافذة أو طلب آخر) — "
                       "انتظر انتهاءه ثم أعد المحاولة.")


def try_now(sess=None):
    """**«جرّب الآن» (المرحلة ١ · قرارُ المالك 2026-10-30: «يعيش دفتر «جرّب الآن»: 1»):** الكشفُ الاصطناعيّ
    المتتبَّع وقراءتُه المسجَّلة — يُبنى دفترُه من النصّ (`statement_qa.showcase`) في مجلّد **هذه** الجلسة
    بمسار الكتابة الواحد (`_ledger_write`)، ثمّ تُعاد الأسطحُ منه بمسار إعادة التشغيل (`_load_from_ledger`).

    **بلا مفتاحٍ وبلا نداء:** لا قارئَ مدفوعًا، ولا نموذجَ تضمين (الفهرسُ يُبنى عند أوّل سؤالٍ في المحادثة،
    وهي بمفتاح الزائر). **والسطحُ العامّ وحده:** المحلّيُّ مجلّدُ بيانات المالك الدائم، وكان الزرُّ سيكتب
    فيه ويحوّل مؤشّرَ كشفه النشِط. **وبلا قفل المهمّة:** القفلُ للعمليّة كلّها (`LOCK_PATH`)، فكان سيرفض
    «جرّب الآن» لكلّ زائرٍ ما دامت قراءةُ زائرٍ آخر جارية، والكتابةُ هنا في مجلّد الجلسة وحدها.
    **وحدُّه المُعلَن:** ضغطُه أثناء قراءةٍ جاريةٍ في الجلسة نفسِها غيرُ محروس.
    """
    if SURFACE != "public":
        raise gr.Error("«جرّب الآن» على السطح العامّ وحده — هنا مجلّدُ بياناتك الدائم، والكشفُ "
                       "الاصطناعيّ يُقرأ فيه برفعه كأيّ كشف.")
    from statement_qa.qa import clear_conversation, reset_memory

    sess = _session(sess)
    try:
        rec = _showcase.recorded()
    except _showcase.RecordMismatch as e:
        raise gr.Error(str(e))
    # **الكشفُ السابقُ في الجلسة يُغادَر كما تغادره قراءةٌ جديدة:** خيطُ محادثته يُمسح وحافظتُه تُغلق
    # (الترتيبُ نفسُه في `_process_pdf_locked` و`_ledger_write`)، وحالتُه كلُّها تُفرَّغ — فلا يُقرأ
    # حكمٌ من كشفٍ آخر (فحصُ التذييل · الترتيب · الكلفة) على هذا.
    old_key = _ledger_key(sess)
    if old_key:
        old_path = _ledger_ui.ledger_file(sess.home, old_key)
        clear_conversation(old_key, memory_path=old_path if old_path.exists() else None)
        reset_memory(old_path)
    sess.state.clear()
    sess.state.update(source_sha=rec["source_sha256"], source_name=rec["source"],
                      rows_contract=rec["rows"], footers=rec["footers"], n_pages=rec["n_pages"])
    written = _ledger_write(sess)
    if not written.get("ok") or not _load_from_ledger(sess, index=False):
        raise gr.Error(f"تعذّر بناءُ دفتر «جرّب الآن» — {written.get('message') or 'الدفترُ لا يُقرأ'}")
    rows = sess.state["rows"]
    n_susp = _n_suspect(rows)
    summary = (f"**قراءةٌ مسجَّلة لا حيّة** — قرأ النظامُ هذا الكشفَ الاصطناعيّ (`{rec['source']}`) مرّةً "
               f"يوم {rec['read_on']}، ودفترُه بُني الآن في جلستك من نصٍّ في المستودع. "
               f"**بلا مفتاحٍ وبلا كلفة:** الجدولُ وتنزيلُ Excel؛ والأسئلةُ في «اسأل عن كشفك» بمفتاحك. "
               f"• {len(rows)} صفًّا · {sess.state['n_pages']} صفحات · مشبوهٌ بالسلسلة {n_susp}")
    summary = reading_certificate(rows, sess.state.get("verdicts") or {}, int(sess.state["n_pages"]), summary,
                                  lead="كشفٌ تجريبيٌّ اصطناعيّ قُرئ مسبقًا — تصفّحه ونزّله بلا كلفة، والأسئلةُ بمفتاحك.")
    # **ولا سطرَ «فحص الصفحات» للكشف التجريبيّ** (ملاحظةُ المالك 2026-12-02): لا قراءةَ فيه، فالسطرُ ضجيجٌ تقنيّ.
    intake_note = ""
    gallery_out = _close_pages(sess, _pages_to_pngs(str(_showcase.PDF)))
    return (summary, filter_rows(sess=sess), _kpi_of(rows), gallery_out,
            "كل الأعمدة", "", "", "", intake_note, sess)


def _view_rows(contract: list[dict], offset: int = 0) -> list[dict]:
    """**صفوفُ العرض/الأسئلة مشتقّةٌ من صفوف العقد — لا بناءٌ ثانٍ (F5 · مقعدُ البنية):**

    كانت تُبنى مستقلّةً عن القراءة نفسِها، فصار لتصنيف «حركة/افتتاح» و«حكم السلسلة» موضعان يزيغان
    (يُعدَّل أحدُهما ويبقى الآخر). والسطحان يبقيان مختلفَين بمفاتيحهما (`kind`/`ok`/`type` للعرض ·
    العقدُ بعشرين عمودًا للدفتر) — **لكنّ المعنى يُحسب مرّةً واحدةً في `build_page_rows`.**

    **و`seq` رقمُ الصفّ على مستوى الكشف (R130 · إصلاحُ مقعد البنية):** الشاشةُ كانت تُرقّم صفوفَ
    العرض 1..n، والأدواتُ تُرقّم صفوفَ العقد 1..m — وكلُّ صفٍّ بلا رصيدٍ يُزيح الرقمين. فرقمُ الشاشة
    صار **موضعَ الصفّ في العقد** (والقاعدةُ تخزّنه `seq`)، فما تستشهد به أداةٌ هو ما تراه العين.
    `offset` موضعُ أوّل صفٍّ من هذه الدفعة في العقد (يُبنى صفحةً صفحةً ثمّ يُجمَع).
    """
    out: list[dict] = []
    for i, c in enumerate(contract):
        if c.get("balance") is None:      # سطرٌ بلا رصيد ليس حركةً في العرض أيضًا (كما كانت)
            continue
        opening = bool(c.get("opening"))
        out.append({"seq": offset + i + 1,     # رقمُ الصفّ على مستوى الكشف — يُقرأ في الشاشة والاقتباس
                    "page": c["page"],
                    "kind": "opening" if opening else "txn",
                    "balance": c["balance"],
                    "movement": None if opening else c.get("derived_movement"),
                    "printed_mv": c.get("printed_movement"),
                    "side": c.get("side") or "",
                    "ok": c.get("chain_ok"),
                    "desc": c.get("desc"), "date": c.get("date")})
    return out


def _view_rows_from_contract(contract: list[dict]) -> list[dict]:
    """صفوفُ العرض/الأسئلة من **صفوف القاعدة** — `_view_rows` نفسُها مع ترجمة `pg`⇒`page`.

    **العِلّة (R130):** بعد إعادة تشغيل التطبيق لا حالةَ في الذاكرة؛ فإعادةُ بناء الأسطح من القاعدة
    تحتاج سطحَ العرض بلغته (`kind`/`ok`/`type`) — وهو **نفسُ الباني** المستعمل بعد القراءة، لا نسخةً
    ثانيةً منه. والترجمةُ الوحيدةُ `pg`⇒`page` (اسمُ العمود في القاعدة).
    """
    rows = _view_rows([{**r, "page": r.get("page", r.get("pg"))} for r in contract])
    # **والنوعُ هنا أيضًا (البروفةُ الحيّة 2026-10-31):** مسارُ القراءة يصنّف بعد البيان، وهذا البانيُ لم يكن يصنّف ⇒
    # جدولُ «جرّب الآن» وما بعد إعادة التشغيل كتبا «حركة» لكلّ صف، وأدواتُ الوكيل تصنّف من القاعدة نفسِها. فالمصنِّفُ
    # الواحدُ (`annotate_types`) يُنادى هنا، والبيانُ في القاعدة نهائيّ فلا يتغيّر التصنيفُ بعده.
    annotate_types(rows)
    return rows


def _ledger_path_for(sess, key: str | None = None) -> Path:
    """ملفُّ قاعدةِ الكشف الحاليّ — **في مجلّد بيانات المستخدم** لا في المستودع."""
    return _ledger_ui.ledger_file(sess.home, key or _ledger_key(sess))


def _file_sha256(path) -> str:
    """هويّةُ الكشف — **موضعٌ واحد** (`ledger.source_sha256` بـ`hashlib.file_digest` · R132-2).

    لا حلقةَ تجزئةٍ هنا: الحلقةُ اليدويّةُ الثالثة كانت نسخةً من دالّةٍ في المكتبة القياسيّة،
    وتفرّقُ النسخُ تُفرّق المفاتيحَ صامتة.
    """
    return _ledger.source_sha256(path)


def _ledger_write(sess) -> dict:
    """**القراءةُ تكتب القاعدةَ عند انتهائها (R130 · الخيار ١)** — لا زرٍّ منفصل.

    تُكتب صفوفُ العقد (٢٢ عمودًا) وأحكامُ الصفحات وأرقامُ تذييلها المطبوعة. والنَّصُّ على صفوف
    **العقد** لا العرض: العرضُ بلا `row_no` فتسقط الكتابةُ (`IntegrityError` — درسُ الزرّ القديم).
    والفشلُ **يُعلَن ولا يُسقط القراءة**: القراءةُ تمّت، والقاعدةُ بياناتٌ مشتقّةٌ تُعاد.

    **وسياسةٌ واحدةٌ للكاتبين (R131-3):** التقليمُ دائمًا — صفوفُ القاعدة هي صفوفُ هذه القراءة
    وحدَها، فتَبقى الشاشةُ والقاعدةُ والأدواتُ على الترقيم نفسه. والصفحةُ المتعثّرة **تُسمّى** في
    سطر الحالة، ولا تُخدَم صفوفٌ من قراءةٍ سابقة (لا رقمَ لصفّين).
    """
    rows = _ledger_rows(sess)
    if not rows:
        return {"ok": False, "message": "لا صفوفَ لكتابة قاعدةٍ منها."}
    old_key = sess.state.get("ledger_key")
    if not sess.state.get("source_sha"):
        return {"ok": False, "message": "لا هويّةَ للمصدر — لا تُكتب قاعدةٌ بلا بايتاتِ الكشف."}
    key = _ledger.statement_key(sess.state["source_sha"])
    path = _ledger_ui.ledger_file(sess.home, key)
    try:
        conn = _ledger.open_ledger(path)
        try:
            stats = _ledger.ingest(conn, rows, _ledger.pages_from_state(rows, sess.state.get("footers") or {}),
                                   n_pages=sess.state.get("n_pages"))
        finally:
            conn.close()
    except _ledger.LedgerUnavailable as e:
        return {"ok": False, "key": key, "path": str(path), "message": f"تعذّرت كتابةُ القاعدة — {e}"}
    sess.state["ledger_key"] = key
    try:
        _ledger_ui.active_set(sess.home, key, sess.state.get("source_name") or "")
    except OSError as e:                       # المؤشّرُ فشل وحدَه — القراءةُ والقاعدةُ سليمتان
        return {"ok": False, "key": key, "path": str(path), "stats": stats,
                "message": f"كُتبت القاعدةُ ({stats['rows']} صفًّا) لكن تعذّر تثبيتُ المؤشّر — {e}"}
    # **وتُغلق حافظةُ الكشف السابق عند التبديل** (مقعدُ البنية P2): كانت `_MEMORY`/`_HOLDERS`
    # تنمو بلا إخلاء — كلُّ كشفٍ يُفتح يترك متّصلاً ورسمًا حيّين حتى خروج العملية.
    if old_key and old_key != key:
        try:
            from statement_qa.qa import reset_memory   # noqa: PLC0415 — يفتح الحافظةَ عند الحاجة وحدها

            reset_memory(_ledger_ui.ledger_file(sess.home, old_key))
        except Exception:                      # noqa: BLE001 — لا يُسقط كتابةً تمّت
            pass
    note = (f"قاعدةُ الكشف: **{stats['rows']}** صفًّا · **{stats['pages']}** صفحة · "
            f"**{stats.get('pruned_rows', 0)}** صفًّا قديمًا أُزيل")
    return {"ok": True, "key": key, "path": str(path), "stats": stats, "message": note}


def _load_from_ledger(sess, key: str | None = None, *, index: bool = True) -> bool:
    """يُعيد بناء أسطح السؤال من **القاعدة وحدها** — لتبقى بعد إغلاق التطبيق (قبولُ R130).

    يُنادى حين لا `store` في الحالة (بعد إعادة تشغيل) وقبل أيّ سؤال: الصفوفُ من `rows_verified`،
    والتذييلاتُ من `pages`، والقطعُ/الفهرسُ يُعاد بناؤهما من الصفوف نفسِها (بلا نموذجٍ مدفوع).
    وما لا قاعدةَ له يُعلَن بلا اختراع.
    **و`index=False` («جرّب الآن»):** الفهرسُ الدلاليّ يخدم المحادثةَ وحدها، فلا يُحمَّل نموذجُ التضمين
    (٤٧٠ ميغابايت عند أوّل نداء — مقيسٌ 2026-10-30) لزائرٍ لم يسأل بعد؛ وغيابُ `store` يجعل أوّلَ سؤالٍ يُعيد هذا البناءَ كاملًا.
    """
    key = key or _ledger_key(sess)
    path = _ledger_ui.ledger_file(sess.home, key)
    try:
        conn = _ledger.read_ledger(path)
    except _ledger.LedgerUnavailable:
        return False
    try:
        contract = _ledger.read_rows(conn)
        footers = _ledger.read_footers(conn)
    finally:
        conn.close()
    if not contract:
        return False
    view = _view_rows_from_contract(contract)
    sess.state["rows"] = view
    sess.state["rows_contract"] = contract
    sess.state["footers"] = footers
    # **وأحكامُ الصفحات تُستعاد من القاعدة** (يقرؤها عمودُ «التحقق» في الجدول) — لا تُترك فارغة.
    sess.state["verdicts"] = {int(pg): (f or {}).get("verdict") or "unchecked"
                         for pg, f in footers.items()}
    sess.state["printed_pages"] = {int(pg): (f or {}).get("printed_page")
                              for pg, f in footers.items()}
    # **وأرقامُ الصفوف من العقد:** `_view_rows` تُرقّم بـ`seq` (موضعَ الصفّ في العقد) فيتّفق الاقتباسُ
    # مع الشاشة، ولا حاجةَ لترقيمٍ ثانٍ. **وعددُ الصفحات من جدول `pages`** لا من صفوف العرض: الصفحةُ
    # التي لا صفَّ لها (غلاف/ملخّص) كانت تُنقص العدّ ⇒ فيُقال «ينتهي عند 626» في كشفٍ من 629 (R115-7).
    sess.state["chunks"] = chunk_rows([{**r, "row_no": int(r.get("seq") or i + 1)}
                                  for i, r in enumerate(view)])
    if index:
        sess.state["store"] = build_index(sess.state["chunks"])
    sess.state["n_pages"] = len(footers) if footers else len({r["page"] for r in view})
    sess.state["ledger_key"] = key
    return True


def _intake_outcome(intake, decision: dict) -> str:
    """**رسالةٌ بما حدث فعلًا** مكان خانة «استبعاد الصفحات المرفوضة» (البند ١١).

    كانت خانةً فارغةً افتراضًا تُقرأ نقصًا، ولا تقول ما وقع. والآن يقول السطرُ الحقيقةَ بعد الفحص:
    لم يُستبعد شيءٌ لأنّ كلّ الصفحات قُرئت، أو يسمّي المستبعَدَ بعدده وسببه — ويُذكر ما تُرك فارغًا.
    """
    skipped = list(decision.get("skipped") or [])
    blank = list(decision.get("blank") or [])
    if decision.get("blocked"):
        bits = []
        if skipped:
            bits.append(f"**{len(skipped)}** صفحةً مرفوضةً تحتاج إعادةَ تصوير ("
                        + "، ".join(f"ص{p}" for p in skipped[:8])
                        + (" …" if len(skipped) > 8 else "") + ")")
        if blank:
            bits.append(f"**{len(blank)}** ورقةً فارغة")
        return ("**لم تبدأ القراءة ولم يُدفع شيء** — " + " · ".join(bits) +
                ". أعد تصويرَها وارفع الملفَّ من جديد.") if bits else \
               "**لم تبدأ القراءة ولم يُدفع شيء.**"
    if not skipped and not blank:
        return "**لم يُستبعد شيء — قُرئت الصفحاتُ كلُّها.**"
    bits = []
    if skipped:
        bits.append(f"استُبعدت **{len(skipped)}** صفحةً مرفوضةً بلا قراءة "
                    f"({intake.reason(skipped[0]) if skipped else ''}): "
                    + "، ".join(f"ص{p}" for p in skipped[:8])
                    + (" …" if len(skipped) > 8 else ""))
    if blank:
        bits.append(f"وتُرك **{len(blank)}** ورقةً فارغةً بلا قراءة")
    return " · ".join(bits) + " — وما عداها قُرئ."


def _footer_delta_nonzero(now, prev) -> bool:
    """**هل يُظهر تذييلُ الصفحة حركاتٍ لها؟** الفرقُ بين إجمالياتها المتراكمة وإجمالياتِ سابقتها.

    تُستعمل لتمييز «قراءةٍ فاشلةٍ أرجعت مصفوفةً فارغة» من «صفحةٍ فارغةٍ حقًّا» (الصفحةُ الختامية مثلًا:
    سطورُها في مربّع الملخّص ولا حركةَ لها). والمقارنةُ على `FooterReading` أو `None`:
    تذييلٌ غيرُ مقروء ⇒ **لا حكم** (تُترك الصفحةُ بلا وسم، ولا يُخمَّن لها عطب).
    """
    if now is None:
        return False
    for f in ("debits", "credits"):
        a = getattr(now, f, None)
        b = getattr(prev, f, None) if prev is not None else Decimal("0")
        if a is None or b is None:
            continue
        if a != b:
            return True
    return False


def _close_pages(sess, pages) -> list[str]:
    """ينسخ صورَ المعرض إلى حافظة Gradio **ثمّ يُغلق** مجلّدَ الصور المؤقّت (R130-2).

    والنسخُ قبل الإغلاق شرطٌ: `move_resource_to_block_cache` تقرأ الملفّ الآن؛ وبعده يصير المجلّدُ
    مُنظَّفًا. والقائمةُ العاديّة (ضابطٌ يستبدل `_pages_to_pngs`) تمرّ بلا إغلاق.
    """
    out = []
    for p in pages:
        try:
            out.append(_cache_path(sess, gallery, p))
        except Exception:                    # noqa: BLE001 — صورةٌ تعذّرت لا تُسقط القراءة
            continue                          # **ولا يُعاد مسارٌ داخل مجلّدٍ سيُحذف** (كان صورةً مكسورة صامتة)
    close = getattr(pages, "close", None)
    if callable(close):
        close()
    return out


def _process_pdf_locked(sess, pdf_path: str, progress, skip_rejected: bool = False,
                        api_key: str | None = None):
    # **مفتاحُ هذه القراءة يُحسم أوّلًا (المرحلة ١):** على السطح العامّ بلا مفتاح زائرٍ لا يقع شيء —
    # لا مسحَ لمحادثةٍ ولا تحويلَ صفحاتٍ ولا نداء — والمفتاحُ يُمرَّر إلى كلّ نداءٍ مدفوعٍ أدناه.
    key = _read_key(api_key)
    # **ومسحُ ذاكرة المحادثة هنا لا يتوقّف على ترتيب مستمعَي الزرّ** (تصحيحُ مقعد البنية 2026-10-08):
    # الحالةُ **قبل استبدالها** في كلِّ ترتيبٍ ⇒ يُمسح خيطُ الكشف المُغادَر فعلًا؛ ومع مسحِ
    # `_reset_qa_surfaces` عند النقر تُغطّى كلُّ سيناريوهات العودة (كشفٌ جديد · إعادةُ قراءة ·
    # رجوعٌ إلى قديم) **بالترتيب لا بالتُّخمَّن**.
    from statement_qa.qa import clear_conversation

    old_key = _ledger_key(sess)
    old_path = _ledger_ui.ledger_file(sess.home, old_key) if old_key else None
    clear_conversation(old_key, memory_path=old_path if old_path and old_path.exists() else None)
    # **هويّةُ الكشف من الملفّ نفسه (R131-2):** تُجزّأ بايتاتُ الـPDF مرّةً هنا، فيُشتقّ منها مفتاحُ
    # القاعدة — كشفان بصيغةٍ وطولٍ واحدين لا يتصادمان بعد اليوم. وإن غاب الملفُ (مسارٌ وهميّ في
    # ضابط) يُترك فارغًا فتعمل البصمةُ الاحتياطيّة — والحدُّ مُعلَن: هويّةٌ بلا محتوى ليست هويّة.
    sess.state["source_sha"] = (_file_sha256(pdf_path)
                           if Path(pdf_path).exists() else None)
    pages = _pages_to_pngs(pdf_path)
    try:

        # فحصُ ما قبل القراءة (statement_qa.intake): مجانيٌّ ويسبق **أيَّ** استدعاءٍ مدفوع — حتى
        # فحصَ المصرف. **والسياسةُ لم تتغيّر بإزالة الخانة (إصلاحُ مقعدَي المواصفة والمعايير P1):**
        # الخانةُ كانت `value=False` بالتصميم ⇒ صفحةٌ مرفوضةٌ واحدة **توقف** القراءةَ وتُسمّى. وإزالتُها
        # للرسالة لا تُحوّلها إلى استبعادٍ تلقائيّ: كان ذلك يقرأ ويدفع مقابل كشفٍ ناقصٍ بلا قرار العميل.
        # فالمسارُ الباقي: توقّفٌ مسمًّى وإعادةُ تصوير؛ واستعادةُ «المتابعة بالاستبعاد» قرارُ المالك.
        progress(0.0, "فحص الصفحات قبل القراءة…")
        gate_fn, kind_fn = _local_checks(pages)
        intake = inspect_locally(pages, gate_fn, kind_fn)
        decision = plan(intake, bool(skip_rejected))
        intake_note = _intake_outcome(intake, decision)
        if decision["blocked"]:
            sess.state.clear()   # لا تُجيب الأسئلةُ عن ملفٍّ سابقٍ بعد رفعِ ملفٍّ لم يُقرأ
            sess.state["intake"] = {"gate": intake.gate, "kinds": intake.kinds, **decision}
            return (blocked_message_ar(intake), _rows_df([], {}), "", _close_pages(sess, pages),
                    "كل الأعمدة", "", "", "", intake_note)

        # «بنك غير مدعوم» جملة واضحة بدل فشل غامض — فحص واحد للصفحة الأولى،
        # ويفشل مفتوحاً: أي التباس يمرّر التشغيل (لا قرار على تخمين).
        bank_usage: dict = {}
        try:
            bank = probe_bank(pages[0], stats=bank_usage, api_key=key)
        except Exception:
            bank = {"verdict": "unknown", "bank": None}
        if bank["verdict"] == "other":
            raise gr.Error(f"يبدو أن هذا الملف لا يخص مصرف الراجحي "
                           f"(ظهر: «{bank['bank']}») — الإصدار الحالي يدعم "
                           f"كشوف الراجحي فقط.")

        all_rows = []
        # **ونسخةُ العقد (`ledger.COLUMNS` · ٢٢ عمودًا) — للسطح الذي يستهلكها وحدَه:** زرُّ التنزيل
        # (الدفتر ثمّ الإكسل). أما `all_rows` فهي سطحُ العرض/الأسئلة بلغته (`kind`/`ok`/`type`) — سطحان
        # لاستهلاكين مختلفين، **والعقدُ له بانٍ واحد** (`statement_qa.contract_rows.build_page_rows`)
        # يناديه سطرُ الأوامر أيضًا (قرارُ المالك 2026-10-07 · الخيار (أ) · مراجعة ٩٦).
        rows_contract: list[dict] = []
        failed_pages: list[int] = []
        footer_checks: list[dict] = []
        era_pages: dict[int, list] = {}
        page_dates: dict[int, list] = {}
        boundaries = {"txn": 0, "carry": 0, "anchor": 0}
        usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}
        # cumulative debits/credits for the footer oracle (footer totals are
        # cumulative-to-date — verified against real reads 2026-09-14)
        cum = {"debits": Decimal("0"), "credits": Decimal("0")}
        cum_broken = False

        def _merge_usage(stats: dict) -> None:
            if not stats:
                return
            usage["calls"] += 1
            for k in ("prompt_tokens", "completion_tokens"):
                usage[k] += int(stats.get(k) or 0)
            c = stats.get("cost")
            if isinstance(c, (int, float)):
                usage["cost"] = round(usage["cost"] + c, 6)

        _merge_usage(bank_usage)
        prev_closing = None
        prev_footer = None
        page_nos: list[tuple[int, int | None]] = []
        prev_page_no: int | None = None
        recoveries: list[dict] = []
        page_rereads: list[dict] = []
        fail_streak = 0
        abort_reason = ""

        def over_cap() -> bool:
            return usage["cost"] > MAX_UI_COST_USD

        # ١) التذييلاتُ أولًا (قصاصةٌ صغيرةٌ لكلّ صفحة): مفتاحُ الترتيب (ordering.footer_order)، وهي
        # نفسُها تُستعمل في تحكيم الصفحة أدناه — فلا يُدفع التذييلُ مرّتين. **وللمرور حدّاه كالقراءة**
        # (مراجعة ٧٠ · R70-2): سقفُ الكلفة قبل كلّ استدعاء، ووقفٌ بعد FAIL_STREAK_LIMIT إخفاقاتٍ متتالية —
        # كان يسبقهما ويبتلع أخطاءه، فانقطاعُ المزوّد يُدفع ثمنُه صفحةً صفحة قبل أن يوقفه شيء.
        footers: dict = {}
        footer_failed: list[int] = []
        n_proc = len(decision["process"])
        for i, pg in enumerate(decision["process"]):
            if over_cap():
                abort_reason = (f"أُوقف التشغيل قبل قراءة الصفوف عند إطار الصفحة {pg}: تجاوز سقف "
                                f"الكلفة (${MAX_UI_COST_USD:.2f} لهذا المسار).")
                break
            progress(0.05 * i / n_proc, f"قراءة إطار الإجماليات {i + 1}/{n_proc}…")
            fst: dict = {}
            try:
                footers[pg] = read_footer(pages[pg - 1], stats=fst, api_key=key)
                fail_streak = 0
            except Exception:
                footers[pg] = None
                footer_failed.append(pg)
                fail_streak += 1
            finally:
                _merge_usage(fst)
            if fail_streak >= FAIL_STREAK_LIMIT:
                abort_reason = (f"أُوقف التشغيل قبل قراءة الصفوف عند إطار الصفحة {pg}: "
                                f"{fail_streak} إخفاقات متتالية في قراءة الإطارات (انقطاع المزوّد؟).")
                break
        if abort_reason:
            sess.state.clear()   # لا تُجيب الأسئلةُ عن ملفٍّ سابق
            raise gr.Error("⛔ " + abort_reason + " لم يُقرأ صفٌّ واحد.")

        # ٢) الصفوفُ بترتيب الملف — والترتيبُ يُقرَّر بعدها، لأن شاهدَيه الثانيين (الرقمُ المطبوع والتجاورُ
        # المُثبت حسابًا) لا يوجدان إلا بعد القراءة (مراجعة ٧٠ · R70-1). عددُ الاستدعاءات لا يتغيّر.
        raw_by_pg: dict[int, list] = {}
        page_no_by_pg: dict[int, int | None] = {}
        attempted: list[int] = []
        pages_without_rows: list[int] = []
        fail_streak = 0
        for i, pg in enumerate(decision["process"]):
            progress(0.05 + 0.8 * i / n_proc, f"قراءة صفحة {pg} ({i + 1}/{n_proc})…")
            if over_cap():
                abort_reason = (f"أُوقف التشغيل عند الصفحة {pg}: تجاوز سقف الكلفة "
                                f"(${MAX_UI_COST_USD:.2f} لهذا المسار).")
                break
            attempted.append(pg)
            st: dict = {}
            try:
                raw_by_pg[pg] = read_rows_vlm(pages[pg - 1], stats=st, api_key=key)
                page_no_by_pg[pg] = st.get("page_no")
                fail_streak = 0
                # **وصفحةٌ بلا صفوفٍ ليست صفحةً فارغةً بالضرورة (قاسه قياسُ البروفة ٢٠٢٦-٠٩-٣٠):**
                # إجابةٌ صحيحةُ الشكل لكنها مصفوفةٌ فارغة تمرّ بلا استثناء ⇒ كانت صفحةٌ كاملةٌ تُفقد
                # صامتةً (الجدولُ ٩٤ صفًّا بدل ١٠٤، وإعادةُ قراءة الصفحة نفسِها أعادت صفوفَها العشرة).
                # فما دام تذييلُ الصفحة يُظهر حركاتٍ لها (دلتا الإجماليات المتراكمة عن السابقة) ⇒ تُسمّى.
                _prev_pg = decision["process"][i - 1] if i else None
                if not (raw_by_pg.get(pg) or []) and _footer_delta_nonzero(
                        footers.get(pg), footers.get(_prev_pg) if _prev_pg else None):
                    pages_without_rows.append(pg)
            except Exception:
                # one flaky page must never kill the whole run (transient VLM /
                # JSON glitches) — record it, keep going, report it honestly.
                # But EVERY page failing is a provider outage, not bad luck: four
                # attempts with 10/20/40s backoff ≈ 70s per page, so 629 pages
                # would spin ~12 hours and produce nothing. Five in a row stops it.
                failed_pages.append(pg)
                fail_streak += 1
            finally:
                _merge_usage(st)
            if fail_streak >= FAIL_STREAK_LIMIT:
                abort_reason = (f"أُوقف التشغيل عند الصفحة {pg}: "
                                f"{fail_streak} إخفاقات قراءة متتالية "
                                f"(انقطاع المزوّد؟) — والصفحات المقروءة محفوظة "
                                f"في هذه النتيجة.")
                break

        # ٣) الترتيب: ترتيبُ التذييلات مرشَّح، لا يُطبَّق إلا بلا تناقضٍ ولا تكرار وبشاهدٍ ثانٍ لكلّ صفحةٍ ينقلها
        # (ordering.decide_order) — والشاهدان يُقاسان على الترتيب المرشَّح نفسه، مجّانًا.
        footer_tuples = {pg: (f.debits, f.credits) if f else None
                         for pg, f in footers.items() if pg in attempted}
        fo = footer_order(footer_tuples)
        printed_by_pg = {pg: n for pg, n in page_no_by_pg.items() if isinstance(n, int)}
        cand_pairs = adjacency(fo["order"], footer_tuples, _own_sums(fo["order"], raw_by_pg),
                               printed_by_pg)
        order_now, order_held = decide_order(attempted, fo, printed_by_pg, cand_pairs)

        # ٤) الاشتقاقُ والتحكيمُ بالترتيب المقرَّر — والاستدراكاتُ المدفوعة تحترم السقف أيضًا.
        own_by_pg: dict[int, tuple] = {}
        for i, pg in enumerate(order_now):
            img = pages[pg - 1]
            progress(0.85 + 0.08 * i / max(1, len(order_now)), f"تحقّق الصفحة {pg}…")
            if pg not in raw_by_pg:
                cum_broken = True  # cumulative footer chain is now unverifiable
                continue
            raw_rows = raw_by_pg[pg]
            rows = chain_derive(raw_rows, prev_balance=prev_closing)
            page_no = page_no_by_pg.get(pg)
            page_nos.append((pg, page_no))
            gap_missing: list[int] = []
            if (isinstance(page_no, int) and isinstance(prev_page_no, int)
                    and page_no > prev_page_no + 1):
                # قفزة في الترقيم المطبوع ⇒ الأوراق بينهما غائبة من المسح، ودلتا
                # الإطار التالية تقيس حركاتها لا خطأً في هذه الصفحة.
                gap_missing = list(range(prev_page_no + 1, page_no))
            # مرساة حدّية غير محسومة؟ استدراك مقيد: إعادة قراءة موضعية تُقبل
            # فقط إذا أغلقت السلسلة (ما كشفه ص11 في السلايس).
            if i > 0 and rows and rows[0].get("boundary") == "anchor" and not over_cap():
                rst: dict = {}
                raw_rows, recovered = recover_anchor(
                    raw_rows, prev_closing, img, pg, rst, api_key=key)
                _merge_usage(rst)
                if recovered is not None:
                    rows = chain_derive(raw_rows, prev_balance=prev_closing)
                    recoveries.append({"page": pg, "amount": str(recovered)})
            footer = footers.get(pg)
            # تحكيم الصفحة: انزياح عن الفوتر يُطلق قراءة جديدة واحدة، تُقبل فقط
            # إذا كانت بلا شكوك وتُطابق دلتا الفوتر (معزولة عن أي تلوث سابق).
            if (not gap_missing and not over_cap()
                    and page_diverged(rows, cum, prev_footer, footer, cum_broken)):
                pst: dict = {}
                fresh_raw, accepted, note = try_page_reread(
                    img, cum, prev_footer, footer, prev_closing, pst, api_key=key)
                _merge_usage(pst)
                if accepted and fresh_raw is not None:
                    raw_rows = fresh_raw
                    rows = chain_derive(raw_rows, prev_balance=prev_closing)
                    if i > 0 and rows and rows[0].get("boundary") == "anchor" and not over_cap():
                        rst2: dict = {}
                        raw_rows, rec = recover_anchor(
                            raw_rows, prev_closing, img, pg, rst2, api_key=key)
                        _merge_usage(rst2)
                        if rec is not None:
                            rows = chain_derive(raw_rows,
                                                prev_balance=prev_closing)
                            recoveries.append({"page": pg, "amount": str(rec)})
                    page_rereads.append({"page": pg, "note": note})
            if i > 0 and rows:
                b = rows[0].get("boundary")
                if b in boundaries:
                    boundaries[b] += 1
            era_pages[pg] = [t for r in rows
                             for t in (r.get("raw_movement"), r.get("raw_balance"))
                             if t]
            page_dates[pg] = [r.get("date") for r in rows]
            chk = check_page_footer(rows, footer, prior=cum, skip=cum_broken)
            # أساس العرض = دلتا الصفحة متى توفّرت (تعزل الصفحة عن أي تلوث سابق).
            if delta_checkable(prev_footer, footer):
                dchk = delta_status(rows, prev_footer, footer)
                if dchk["status"] != "unchecked":
                    chk = {**chk, **dchk, "basis": "delta"}
            elif chk.get("status") == "mismatch":
                chk = {**chk, "status": "unchecked"}
            if gap_missing and delta_checkable(prev_footer, footer):
                chk = {**chk, "status": "gap", "basis": "delta",
                       "missing_sheets": gap_missing}
            if chk.get("own"):
                cum["debits"] += chk["own"]["debits"]
                cum["credits"] += chk["own"]["credits"]
            footer_checks.append({"page": pg, **chk})
            if chk.get("own"):
                own_by_pg[pg] = (chk["own"]["debits"], chk["own"]["credits"])
            prev_footer = footer
            prev_page_no = page_no
            # **والعقدُ يُبنى أوّلًا، ثمّ يُشتقّ العرضُ منه (F5):** ترتيبٌ واحدٌ للمعنى — والعقدُ هو ما
            # يقرؤه كاتبُ الإكسل والدفتر. (العلّةُ المقيسة: كانت ٩ حقولٍ من ٢٢ في موضع البناء ⇒ زرُّ
            # التنزيل لا يُنتج ملفًّا: `IntegrityError: NOT NULL constraint failed: rows_verified.row_no`
            # ثمّ `KeyError: None`.) والوسائطُ كما يحملها التطبيق: قراءتُه الخامّ (`raw_rows`) وأحكامُ
            # السلسلة (`rows` من `chain_derive`) وحكمُ الصفحة وأعلامُها ورقمُها المطبوع.
            page_contract = build_page_rows(
                pg, raw_rows, rows,
                {"footer": chk.get("status")},
                # **والتحكيمُ غيرُ معلومٍ هنا بإعلانٍ صريح (R96-2):** يُسجَّل في كاش التشغيل (`arbitrated_by`)
                # ويقرؤه مسارُ سطر الأوامر، فلا يعرفه التطبيق ⇒ فخليّةُ «مصدر الإثبات» لصفحةٍ محكَّمة تفرق
                # بين الملفّين. وهذا **صنفُ فرقِ مصدرِ إدخالٍ مُعلَن** كالكلفة والزمن اللذين لا يملكهما التطبيق،
                # لا انزياحُ عقد. (مقيس: لا تظهر على عيّنةٍ بلا تحكيم، وتظهر بـ«تحكيم موثَّق بمصدره».)
                {"recovered": any(x.get("page") == pg for x in recoveries),
                 "reread": any(x.get("page") == pg for x in page_rereads)},
                page_no=page_no)
            rows_contract += page_contract
            # **والموضعُ في العقد يُمرَّر** فيحمل صفُّ العرض رقمَه sess.stateMENT-WIDE كما تحمله الأدوات (R130).
            all_rows += _view_rows(page_contract, offset=len(rows_contract) - len(page_contract))
            # **و`prev_closing` كما كان:** آخرُ رصيدٍ مقروءٍ في الصفحة يقود سلسلةَ التالية — كان يُحدَّث
            # صفًّا صفًّا في حلقة العرض، ويُقرأ الآن من الصفوف نفسِها فلا يُفقد أثرُه.
            _last_bal = next((r["balance"] for r in reversed(rows) if r["balance"] is not None), None)
            if _last_bal is not None:
                prev_closing = _last_bal

        # التواريخُ أولًا: تُستعاد أحيانًا من نصّ بيان قراءة الصفحة، وبيانُ العمود بلا تاريخٍ عن قصد.
        filled_dates = fill_missing_dates(all_rows)
        progress(0.93, "قراءة البيان من عمود البيان…")
        pairs = adjacency(order_now,
                          {pg: (f.debits, f.credits) if f else None for pg, f in footers.items()},
                          own_by_pg, {pos: n for pos, n in page_nos if isinstance(n, int)})
        desc_rep = _desc_pass(order_now, pages, all_rows, pairs, _merge_usage,
                              lambda: usage["cost"] > MAX_UI_COST_USD, api_key=key)
        # والتصنيفُ بعد البيان الأصحّ.
        annotate_types(all_rows)
        # **وأحكامُ الصفحات تُحسب قبل الجدول (المرحلة ١):** كان الجدولُ يُبنى قبل كتابة أحكام هذه القراءة،
        # فيقرأ عمودُ «التحقق» أحكامَ ما في الحالة قبلها (قراءةٍ سابقةٍ أو لا شيء) — ظهر حين صار الحكمُ
        # وسيطًا صريحًا بدل قراءةٍ من الحالة العامّة. والأحكامُ لا تتغيّر بعد هذا الموضع (`footer_checks` تمّت).
        verdicts = verdicts_from_checks(footer_checks)
        rows_view = _rows_df(all_rows, verdicts)

        progress(0.95, "بناء الفهرس…")
        sess.state["rows"] = all_rows
        # **وسطحُ العقد يُكتب باسمه (لا يُخلط بسطح العرض):** يقرؤه زرُّ التنزيل وحده، فيبقى التحويلُ
        # في الدفتر على عقدٍ كامل — وهذا ما كان غائبًا فسقط الزرُّ.
        sess.state["rows_contract"] = rows_contract
        # **نطاقُ الكشف يُكتب حيث يُعرَف (R93-1):** `_scope_text` يقرأ `n_pages` و`source_name`، ولم يكن
        # يكتبهما أحد ⇒ كان يقول للنموذج «0 صفحة» في **كلّ** سؤال، وهو نصٌّ كاذبٌ يبلغ التلقين. فيُكتبان
        # هنا من الملفّ المقروء نفسِه — لا من افتراضٍ، ولا من عددٍ ثابت.
        sess.state["n_pages"] = len(pages)
        # **ولا سطرَ ولا مُساعدَ من الأداة المحذوفة (أغلقه مقعدُ المواصفة · SPEC-96-2):** كان هنا شرحٌ
        # بنصّ الحاضر («يحتاجها زرُّ التنزيل…») و`_page_no` الجاهزةُ لإعادة شبكها — بعد أن حُذف مفتاحُ
        # `read_pages` ومَن يناديه. فالسطرُ الذي يصف آليةً محذوفةً كنصّ حاضر يُعيد بناءَها، والمُساعدُ الذي
        # لا يناديه أحدٌ يُغري بذلك. حُذفا معًا، والشاهدُ على الإزالة وسببُها في موضعه أعلاه.
        # **ولا مفتاحَ حالةٍ لصفحاتٍ «بلا حركات» (حُذف بالقياس · الدعوى R95-1-a · تبنتها مراجعة ٩٦):** كان
        # يُبنى من عدّ الصفحات المقروءة ليُمرَّر إلى ناقل الإكسل، وقِيس أنّه **لا يُحرّك الخليّةَ المُسلَّمة**
        # (٤ = ٤ = ٤، وهو عددُ ملفّ سطر الأوامر) — فالعدُّ من أحكام الدفتر، **وأخطرُ منه** أنّه كان يُلصق
        # وسمَ «لا حركات» على ما يُسمّيه التطبيقُ نفسُه «قراءةٌ فاشلة». فبقي المعنى في مصدره الواحد.
        sess.state["source_name"] = Path(pdf_path).name
        # **وخريطةُ الأرقام المطبوعة (R93-4):** يُمرّرها زرُّ التنزيل إلى ناقل الإكسل، فيُكتب رقمُ
        # الصفحة المطبوع من **مصدره** (قراءةُ الورقة) لا من خريطةٍ محلّيّةٍ ولا `None`.
        sess.state["printed_pages"] = dict(page_no_by_pg)
        sess.state["chunks"] = chunk_rows(
            [{**r, "row_no": int(r.get("seq") or i + 1)} for i, r in enumerate(all_rows, start=1)])
        sess.state["store"] = build_index(sess.state["chunks"])
        # **التذييلاتُ المطبوعةُ بصيغةٍ واحدة (R77):** تُبنى من القراءات والأحكام في موضعٍ واحد —
        # `statement_qa.page_footers` — فيرثها مسارُ القراءة (هنا) ومسارُ القياس معًا، ولا نسخةَ ثانيةَ
        # تزيغ بصمت. الأرقامُ كما ظهرت في الورقة، وحكمُها معها.
        printed_footers = printed_footers_from(footers, footer_checks, money=_money)
        sess.state["footer_checks"] = footer_checks
        sess.state["footers"] = printed_footers
        # أحكام الصفحة بلغة واحدة تُقرأ في كل سطح: الجدول والتصدير والأسئلة
        sess.state["verdicts"] = verdicts
        sess.state["usage"] = usage
        sess.state["boundary_recoveries"] = recoveries
        sess.state["page_rereads"] = page_rereads
        sess.state["page_numbers"] = check_page_numbers(sorted(page_nos))   # بمواضع الملف
        era_fp = fingerprint_pages(era_pages)
        order = check_order(page_dates)
        sess.state["era"] = era_fp
        sess.state["order"] = order
        sess.state["footer_order"] = fo
        sess.state["order_held"] = order_held
        sess.state["footer_failed"] = footer_failed
        sess.state["desc_pass"] = desc_rep
        sess.state["intake"] = {"gate": intake.gate, "kinds": intake.kinds, **decision}
        if not all_rows:
            raise gr.Error("تعذرت قراءة الكشف — انقطاع مؤقت من خدمة القراءة. أعد المحاولة.")
        n_pages = len(pages)
        if n_pages == 1:
            pages_ar = "صفحة واحدة"
        elif n_pages == 2:
            pages_ar = "صفحتين"
        elif 3 <= n_pages <= 10:
            pages_ar = f"{n_pages} صفحات"
        else:
            pages_ar = f"{n_pages} صفحة"
        if failed_pages:
            base = (f"⚠ تمّت قراءة {n_pages - len(failed_pages)} من {n_pages} صفحة "
                    f"(تعذرت: {failed_pages}) — جاهز للسؤال عن المقروء")
        else:
            base = (f"✅ تمّت قراءة {pages_ar} وبناء الفهرس — "
                    f"جاهز للسؤال والجواب")
        f_ok = [c for c in footer_checks if c["status"] == "ok"]
        f_bad = [c for c in footer_checks if c["status"] == "mismatch"]
        f_gap = [c for c in footer_checks if c["status"] == "gap"]
        f_absent = [c for c in footer_checks if c["status"] == "absent"]
        f_unchecked = [c for c in footer_checks if c["status"] == "unchecked"]
        # صفحات لا يمكن الحكم عليها وحدها: مجموعها بين إطارين مقروءين هو الدليل.
        # (الدليل تراكمي من بداية الكشف — انظر statement_qa.group_check)
        f_group: list[int] = []
        if f_absent or f_unchecked:
            try:
                from statement_qa.group_check import from_checks

                ok_pages = {c["page"] for c in f_ok}
                f_group = [p for p in from_checks(footer_checks, all_rows)
                           if p not in ok_pages]   # a page is counted once
                sess.state["group_verified"] = f_group
                won = set(f_group)
                f_absent = [c for c in f_absent if c["page"] not in won]
                f_unchecked = [c for c in f_unchecked if c["page"] not in won]
            except Exception:  # noqa: BLE001 — a report must never break the read
                f_group = []
        f_possible = len(f_ok) + len(f_bad) + len(f_group)
        # Two numbers, because one number hid the truth (audit P1-2): the
        # denominator used to be ok+mismatch alone, so a file with four frameless
        # pages and two scan gaps still read «621/621 مطابق» and never named them.
        # ACCURACY says how the checked pages did; COVERAGE says how much of the
        # file was checked — and every remaining class is named in Arabic.
        if f_possible:
            seg_f = (f"تحقق الفوتر: {len(f_ok)}/{f_possible} مطابق (دقة)، "
                     f"وتغطية {f_possible}/{n_pages}")
            if f_bad:
                seg_f = ("⚠ " + seg_f + " — صفحات غير مطابقة: "
                         + "، ".join(str(c["page"]) for c in f_bad))
                if any(c.get("is_paradox") for c in f_bad):
                    seg_f += " (نمط زيغ ×100)"
            if f_group:
                seg_f += (" — مُوثّق بالمجموع بين إطارين مقروءين: "
                          + "، ".join(str(p) for p in f_group))
            _first_in_order = order_now[0] if order_now else None

            def _page_label(c: dict, label: str) -> str:
                """**والصفحةُ تُسمّى بسببها لا برقمها وحدَه (R76-2 · مراجعة ٧٦):** «غير قابلة للتحقق» تُقرأ
                فيُستنتج سببُها — وقد استنتجتُه خطأً فعلًا (رجّحتُ تخطّيًا بعد إعادة قراءةٍ لا يقع في الكود).
                فيُذكر الأساسُ صريحًا: لا مرجعَ سابق (أوّلُ صفحة) · أو لا مكوّنَ قابلَ للمقارنة (الأساسُ
                الفارق) · أو سلسلةٌ منكسرةٌ بتخطّي (صفحةٌ سابقةٌ لم تُقرأ صفوفُها).
                """
                if label != "غير قابلة للتحقق":
                    return str(c["page"])
                if c.get("basis") == "delta":
                    return f"{c['page']} (لا مكوّنَ قابلَ للمقارنة)"
                if c["page"] == _first_in_order:
                    return f"{c['page']} (أوّلُ صفحة — لا مرجعَ سابق)"
                return f"{c['page']} (سلسلةٌ منكسرة/تخطّي)"

            for label, group in (("فجوة مسح", f_gap), ("بلا إطار مطبوع", f_absent),
                                 ("غير قابلة للتحقق", f_unchecked)):
                if group:
                    seg_f += (f" — {label}: "
                              + "، ".join(_page_label(c, label) for c in group))
        else:
            seg_f = "تقرير الفوتر: تعذرت قراءة الإطارات — لا حكم على أي صفحة"
        _verdicts = sess.state.get("verdicts") or {}
        _suspect_pages = sorted({r["page"] for r in all_rows if not r.get("ok")})
        # **الكلفةُ في الملخّص (R74-4 · مراجعة ٧٤):** كانت تُحسب في `usage` ولا تُعرَض في أيّ مكان ⇒ تعذّر
        # تسجيل كلفة تشغيلٍ مدفوع (ووقع فعلًا في بروفة ٢٠٢٦-٠٩-٣٠). وتُوضع **قبل** سطر الفوتر كي لا تدخل
        # النافذةَ التي تقرؤها البوّابة (`تحقق الفوتر` ← أوّل `•`)، فلا تُشوّش حكمَ الفوتر.
        _cost_seg = (f"الكلفة: ${usage['cost']:.4f} · نداءات {usage['calls']}"
                     if usage.get("calls") else "الكلفة: بلا نداءاتٍ مُسجَّلة")
        segs = [base, _cost_seg, seg_f,
                summarize_era_ar(era_fp,
                                 format_effects(_verdicts, _suspect_pages)),
                summarize_order_ar(order, boundaries),
                summarize_footer_order(fo, applied=order_held is None and order_now != attempted,
                                       held=order_held),
                summarize_page_numbers(check_page_numbers(sorted(page_nos))),
                summarize_intake_ar(intake, decision["skipped"]),
                summarize_desc_ar(desc_rep, sum(1 for pg in order_now
                                                if any(r["page"] == pg for r in all_rows)))]
        if abort_reason:
            segs.insert(0, "⛔ " + abort_reason)
        if footer_failed:
            segs.append("⚠ تعذّرت قراءةُ إطار الإجماليات (بلا تحكيمٍ لها): "
                        + "، ".join(f"ص{p}" for p in footer_failed[:8])
                        + (" …" if len(footer_failed) > 8 else ""))
        if filled_dates:
            segs.append(f"تواريخ مُستكملة: {filled_dates}* "
                        f"(لا تاريخ مطبوع في سطرها — سُدّت من الصف السابق)")
        if recoveries:
            segs.append("استُدرك حدّ الصفحة: "
                        + "، ".join(f"ص{r['page']} ({r['amount']})"
                                    for r in recoveries))
        if page_rereads:
            segs.append("أُعيدت قراءة صفحة (مُتحقق): "
                        + "، ".join(f"ص{r['page']}" for r in page_rereads))
        if pages_without_rows:
            segs.append("⚠ صفحةٌ بلا صفوفٍ وتذييلُها يُظهر حركات (قراءةٌ فاشلة لا صفحةٌ فارغة): "
                        + "، ".join(f"ص{p}" for p in pages_without_rows))
        summary = " • ".join(segs)
        # **وقاعدةُ الكشف تُكتب هنا — عند انتهاء المعالجة، لا بزرّ (R130 · الخيار ١).**
        # والفشلُ يُعلَن في سطر الحالة ولا يُسقط قراءةً تمّت (القاعدةُ بياناتٌ مشتقّةٌ تُعاد).
        # **وسياسةٌ واحدة (R131-3):** التقليمُ دائمًا، والصفحةُ المتعثّرة تُسمّى أدناه — لا صفوفَ من
        # قراءةٍ سابقة تبقى بأرقامها فتشير إلى صفّين.
        incomplete = bool(failed_pages or pages_without_rows)
        written = _ledger_write(sess)
        missed = sorted(set(failed_pages or []) | set(pages_without_rows or [])) if incomplete else []
        summary += _ledger_ui.write_note(written, missed)
        summary = reading_certificate(all_rows, sess.state.get("verdicts") or {}, n_pages, summary,
                                      failed_pages=failed_pages or (),
                                      group_verified=sess.state.get("group_verified") or ())
        gallery_out = _close_pages(sess, pages)
        return (summary, rows_view, _kpi_of(all_rows), gallery_out,
                "كل الأعمدة", "", "", "", intake_note)
    finally:
        close = getattr(pages, "close", None)
        if callable(close):
            close()


def prepare_ask(question: str, history, sess=None):
    """Phase 1 (instant): the question appears in the chat immediately and the
    input clears; the heavy answering runs in the chained phase 2 — the owner
    asked for the text to move at once, not after the countdown."""
    sess = _session(sess)
    history = list(history or [])
    q = (question or "").strip()
    sess.state["pending_q"] = q
    if not q:
        return history, "", sess
    history.append({"role": "user", "content": q})
    return history, "", sess


_ARG_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_REF_RE = re.compile(
    r"صفحة\s*([٠-٩0-9]+)[^\d٠-٩]{0,14}?صف(?:وف)?\s*([٠-٩0-9]+)"
    r"(?:\s*[–\-—]\s*([٠-٩0-9]+))?")
_BARE_REF_RE = re.compile(
    r"(?:^|[^\d٠-٩])صف(?:وف)?\s*([٠-٩0-9]+)(?:\s*[–\-—]\s*([٠-٩0-9]+))?")


def _answer_refs(answer: str) -> list[tuple[int | None, int, int]]:
    """Citations inside the answer text: (page|None, first_row, last_row)."""
    return render_answer_refs(answer)


def _rows_for_refs(sess, refs, cap: int = 60) -> pd.DataFrame:
    rows = sess.state.get("rows") or []
    return pd.DataFrame(render_rows_for_refs(
        rows, refs, cap, sess.state.get("verdicts") or {}))


def _evidence_rows(sess, answer: str, sources) -> pd.DataFrame:
    """FALLBACK evidence only (no tool trace — prose answers): rows the ANSWER
    cites, else the retrieval pages. Trace-first lives in ask_followup."""
    refs = _answer_refs(answer)
    if refs:
        df = _rows_for_refs(sess, refs)
        if not df.empty:
            return df
    if not sess.state.get("rows"):
        return pd.DataFrame()
    frames, seen = [], set()
    for h in sources:
        if h["page"] in seen:
            continue
        seen.add(h["page"])
        frames.append(_page_rows_df(sess, h))
        if len(frames) == 2:
            break
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


_EVIDENCE_CAP = 150


def _n_rows_ar(n: int) -> str:
    return count_ar(n, "صف واحد", "صفَّان", "{n} صفوف", "{n} صفاً")


def _note_update(text: str):
    return gr.update(value=text, visible=bool(text))


def _hide_note():
    return gr.update(value="", visible=False)


def _reset_qa_surfaces(sess=None):
    """**كشفٌ جديد ⇒ لا سؤالَ من القديم (R93-2):** المحادثةُ صارت **مُدخَلًا** للنموذج (R92)، فبقاؤها
    يحمل سؤالَ الكشف السابق وجوابَه — بمبلغه واستشهاده («صفحة ٧») — إلى أسئلة الكشف الجديد، وهو الصنفُ
    نفسه الذي أُغلق قبل ٩٢: رقمٌ يُنسب إلى كشفٍ آخر.

    فتُمسح أربعةُ أسطحٍ ومعها **ذاكرةُ المحادثة نفسها** (قرار 98ب · شرط ٢): رسائلُ الخيط تُمحى
    (`clear_conversation`) — لا سطحُ العرض وحده. والمعرّفُ **بصمةُ الكشف الحاليّ** (`_ledger_key`) —
    **وما يضمن الخيطَ المُغادَر في كلِّ ترتيبات النقر** مسحٌ آخرُ في مدخل `_process_pdf_locked`
    حيث الحالةُ قبل استبدالها (تصحيحُ مقعد البنية 2026-10-08) ⇒ وكلُّ سيناريوهات العودة تبدأ
    محادثةً نظيفة **بالقياس لا بالتُّخمَّن**.
    **والمسحُ يقع عند النقر** لا بعد انتهاء القراءة (وهي دقائقُ مدفوعة) — فلا تبقى نافذةٌ يُسأل فيها
    عن القديم، ولا يُنتظر انتهاءُ مسارٍ قد يفشل.
    """
    from statement_qa.qa import clear_conversation

    if not isinstance(sess, Session):
        return [], "", pd.DataFrame(), _hide_note()
    sess.state.pop("evidence_views", None)
    key = _ledger_key(sess)
    path = _ledger_ui.ledger_file(sess.home, key) if key else None
    clear_conversation(key, memory_path=path if path and path.exists() else None)
    return [], "", pd.DataFrame(), _hide_note()


def _evidence_from_numbers(sess, nos: list[int], cited: set[int] | None = None,
                           role: str = "دخلت في حساب الجواب",
                           keep: set[int] | None = None) -> tuple[pd.DataFrame, str]:
    """Rows by their GLOBAL statement numbers — the SAME numbers the tools
    cite and the main table shows, so # stays identical across surfaces.

    **`cited`** (الاستشهادُ المُنوَّع): عمودٌ يُعلِّم ما استشهد به الجواب من الصفوف المعروضة، ويبقى داخل
    السقف إن قُصَّت. **و`role`** ما تقوله الملاحظةُ عن الصفوف — فلا تُسمّى استشهاداتٌ بلا أثرٍ «دخلت في الحساب».
    **و`keep`** ما بُني عليه الجواب (المستشهَدُ به ∪ ما دخل الحساب): يبقى أوّلًا داخل السقف — وإلّا قالت الملاحظةُ
    «4 صفوف بُني عليها الجواب» والقائمةُ ثلاثة، لو وقع الرابعُ بعد الصفّ 150 من صفوف البحث (مراجعةُ Gemini، الجولة ٣).
    """
    rows = sess.state.get("rows") or []
    by_seq = {int(r.get("seq") or idx): r for idx, r in enumerate(rows, start=1)}
    pairs = [(i, by_seq[i]) for i in nos if i in by_seq]
    if not pairs:
        return pd.DataFrame(), ""
    note = f"◽ {_n_rows_ar(len(pairs))} {role}."
    if len(pairs) > _EVIDENCE_CAP:
        note = (f" عُرضت أول {_EVIDENCE_CAP} من أصل "
                f"{_n_rows_ar(len(pairs))} {role}.")
        # المُستشهَدُ به أوّلًا في القصّ ثمّ بترتيب الكشف — فلا يُقصّ ما يُعلَّم
        first = (keep or set()) | (cited or set())
        pairs = sorted(sorted(pairs, key=lambda p: p[0] not in first)[:_EVIDENCE_CAP])
    verdicts = sess.state.get("verdicts") or {}
    df = pd.DataFrame([_row_record(i, r, verdicts) for i, r in pairs])
    if cited:
        df.insert(1, "استشهد به الجواب", ["✓" if i in cited else "" for i, _ in pairs])
        k = sum(1 for i, _ in pairs if i in cited)
        if k < len(pairs):
            note += f" وعلامةُ ✓ على ما استشهد به الجواب منها ({_n_rows_ar(k)})."
    return df, note


def _typed_evidence(sess, res) -> tuple[pd.DataFrame, str]:
    """**الاستشهادُ المُصرَّح به من النوع (أ-٤)** — يُعلَّم في اللوحة، وكلُّ استشهادٍ لا شاهدَ له في
    الأثرِ **يُسمّى** بدل أن يُمرَّر كأنّه مُثبت.

    **واللوحةُ تعرض ما بنى الجواب — الأثر (`used_row_nos`)، لا الاستشهادَ وحده (بروفةُ CP1 · 2026-10-31):**
    كانت تعرض الاستشهادَ وتكتب «دخلت في حساب الجواب» ⇒ قِيس على الرابط الحيّ: أداةُ الجمع جمعت أربعًا
    ولا تُري النموذجَ إلا ثلاثةَ أمثلة، فاستشهد بثلاثٍ وعرضت اللوحةُ ثلاثًا تحت جوابٍ يقول «عبر 4 حركات».
    والأثرُ هو ما يحفظه ملفُّ المحادثة المُصدَّر (`_record_qa_row`) ⇒ **مصدرٌ واحدٌ للسطحين**. وبلا أثرٍ
    أصلًا تُعرض الاستشهاداتُ بلفظها، ولا يُدَّعى أنّها دخلت الحساب.
    """
    cited = set(res.cited_row_ids or [])
    if res.used_row_nos:
        df, note = _evidence_from_numbers(sess, res.used_row_nos, cited=cited,
                                          keep=set(getattr(res, "computed_row_nos", None) or []))
    else:
        df, note = _evidence_from_numbers(sess, res.cited_row_ids, role="استشهد بها الجواب")
    if getattr(res, "unsupported_citations", None):
        note = ((note + " · ") if note else "") + (
            "⚠ استشهادٌ بلا شاهدِ أثر: "
            + ", ".join(f"صف {n}" for n in res.unsupported_citations))
    return df, note


def _scope_n_pages(sess, rows: list[dict]) -> int:
    """عددُ صفحات الكشف المُعلَن للوكيل: من الحالة، وإلّا من **صفحات الصفوف**، وإلّا **صفرٌ بمعنى «غيرُ معروف»**.

    **ولماذا لا يُنشر الصفرُ كما هو (R93-1):** الصفرُ هنا يُقرأ «كشفٌ بلا صفحات»، وهي حقيقةٌ كاذبةٌ تدخل
    تلقينَ الوكيل في كلّ سؤال — والحدُّ الذي يُسقط صنفًا بصمتٍ أسوأُ من توقّفٍ مسموع. فصفرٌ ⇒ يُسمّى
    الغيابُ في `_scope_text` صراحةً، ولمصدرٍ واحدٍ للعدّ يُستعمل `ledger.pages_of` (كما في الدفتر).
    """
    raw = sess.state.get("pages")
    n = len(raw) if isinstance(raw, (list, tuple)) else (sess.state.get("n_pages") or 0)
    try:
        n = int(n)
    except (TypeError, ValueError):
        n = 0
    return n if n > 0 else _ledger.pages_of(rows)


def _scope_text(sess) -> str:
    """نطاقُ الكشف — يُشتقّ من الحالة **بلا افتراض مفتاح**: كلُّ قراءةٍ `.get` ⇒ لا `KeyError`.

    وهذا النطاقُ هو ما يُعلن الوكيلُ عملَه عليه، فسؤالٌ عن «الصفحة ٤» لا يُجاب من كشفٍ آخر.

    **والصيغةُ ليست هنا (R93-10):** هي في `statement_qa.qa.scope_text` — لأنّ أداةَ التقييم تُناديها
    أيضًا، والحزمةُ كانت تُقاس بنطاقٍ فارغٍ بينما التطبيقُ يرسل نصًّا كاملًا. فالواجهةُ تجمع المدخلاتِ
    من حالتها وحدَها، والصيغةُ واحدة.
    """
    rows = sess.state.get("rows") or []
    return _scope_text_of(
        name=sess.state.get("source_name") or sess.state.get("pdf_name") or "",
        n_pages=_scope_n_pages(sess, rows),
        n_rows=len(rows),
        kind=sess.state.get("reader_mode") or "",
    )


def export_xlsx(sess=None):
    """زرُّ التنزيل: **بنفس كاتب سطر الأوامر**، مَرندَرًا من دفترٍ يُكتب من الحالة — **والفرقُ
    المعروفُ محدودٌ ومُسمًّى** (كلفةُ الصفحة وزمنُها: لا يملكهما التطبيق؛ وصفوفُ دعم الجواب
    المبنيّةُ من مخبّآت الصفحات المحكَّمة) — وكلُّ فرقٍ خارج الأصناف المُعلَنة يُسقط البوّابة.

    **ولماذا لا بناءٌ مباشرٌ هنا:** طريقٌ ثانٍ يعني حكمين لملفٍّ واحد يفترقان صامتين. فالنواةُ
    `export_from_state` تكتب الدفترَ ثمّ تستدعي `to_xlsx.build(ledger_db=…)` — وهي المقابَلةُ خليّةً
    بخليّة مع مخرَج الـCLI في `tests/test_app_excel_button.py`.

    **والرفضُ يُعرَض ولا يُبتلع:** كاتبُ الإكسل يرفض التسليم عند اختلاف الاشتقاق أو دورِ التذييل
    (`to_xlsx.py:846`) — ورفضُه إشارةُ أمانةٍ، فيُقرأ نصًّا بدل أن يُخفى.
    """
    from statement_qa.export_from_state import export_xlsx_from_state

    if not isinstance(sess, Session):
        return None, _note_update("**لا كشفَ بعد** — اقرأ كشفًا أوّلًا.")

    # **ولا تبقى نسخةُ الكشف في مجلّدٍ مؤقّت (R93-8 · وأُغلق العمرُ كاملًا في R130-2):** كان كلُّ
    # نقرةٍ تترك في مجلّدٍ **دائم** `ledger.db` (كلُّ الصفوف) و`run/results/pg-*.json` (الصفوفَ
    # الخامّة) وملفَّ الإكسل — أي نسخةً كاملةً من الكشف مقابل كلّ نقرة. فصار البناءُ في
    # `TemporaryDirectory` **يُحذف بانتهاء النداء**، ويُنسخ **ملفُّ الإكسل وحدَه** إلى حافظة Gradio
    # (`move_resource_to_block_cache`) التي يديرها `delete_cache` — لا منظّفٌ يدويّ.
    with tempfile.TemporaryDirectory(prefix="rajhi_xlsx_") as work:
        out, msg = export_xlsx_from_state(
            sess.state.get("rows_contract") or [], sess.state.get("footers"),
            printed_pages=sess.state.get("printed_pages"),
            out_dir=Path(work))
        if out is None:
            return None, _note_update(msg)
        kept = _cache_path(sess, xlsx_file, out)     # نسخةٌ واحدةٌ في حافظة Gradio
    return str(kept), _note_update(msg + " · ونُظّف مجلّدُ العمل (لا نسخةَ صفوفٍ باقية)")


def ask_followup(history, api_key: str = "", sess=None):
    """Phase 2: answer sess.state['pending_q'] and append the reply to the chat.

    Evidence panel = the rows the TOOLS actually selected (execution trace),
    not the examples the answer prose happens to quote (owner report: a
    13-row sum showed only its 3 quoted examples; a compound question
    evidenced only its second segment).
    """
    history = list(history or [])
    if not isinstance(sess, Session):
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    q = sess.state.pop("pending_q", "")
    if not q:
        return gr.skip(), gr.skip(), gr.skip(), gr.skip()
    sess.state.pop("evidence_views", None)      # أدلّةُ السؤال السابق لا تُعرض تحت جوابٍ جديد
    from statement_qa.qa import answer_question, build_llm, remember

    # **والوكيلُ بمفتاح الزائر وحده على السطح العامّ (المرحلة ١):** يُبنى العميلُ بمفتاحه هنا، وغيابُه
    # جوابٌ يُقرأ في المحادثة قبل أيّ نداء. والمحلّيُّ يترك `llm=None` فيبنيه الوكيلُ بمفتاح التطبيق.
    # **وقبل إعادة بناء الأسطح** (مراجعةُ الكود 2026-10-30): بعد «جرّب الآن» لا فهرسَ، وبناؤه يُحمّل
    # نموذجَ التضمين — فلا يُبنى لسؤالٍ يُجاب بـ«ضع مفتاحك».
    llm = None
    if SURFACE == "public":
        visitor = (api_key or "").strip()
        if not visitor:
            history.append({"role": "assistant",
                            "content": "ضع مفتاح OpenRouter الخاصّ بك في خانة المفتاح أوّلًا — "
                                       "السؤالُ هنا بمفتاحك وحدَه، ولا يُحفظ ولا يُسجَّل."})
            return history, "", pd.DataFrame(), _hide_note()
        llm = build_llm(api_key=visitor)
    # **والقاعدةُ تُعيد بناءَ الأسطح بعد إعادة التشغيل (R130):** بلا `store` في الذاكرة تُقرأ
    # الصفوفُ من القاعدة ويُبنى الفهرسُ منها — فالسؤالُ يُجاب ولو فرغت الذاكرة (شرطُ القبول).
    if "store" not in sess.state and not _load_from_ledger(sess):
        history.append({"role": "assistant",
                        "content": "اقرأ كشفك أو جرّب الكشف التجريبيّ أعلى الصفحة أولًا."})
        return history, "", pd.DataFrame(), _hide_note()

    key = _ledger_key(sess)
    memory_path = _memory_path(sess)
    ledger_path = _ledger_ui.ledger_file(sess.home, key) if key else None
    if ledger_path is not None and not ledger_path.exists():
        ledger_path = None
    # **والذاكرةُ في ملفّ الجلسة وحده — فبلا ملفٍّ لا ذاكرة (الشرط ٣ · مراجعةُ الأمان 2026-10-30):**
    # `memory_path=None` كان يقع على حافظةٍ واحدةٍ للعمليّة كلّها (`qa._MEMORY_KEY_DEFAULT`، للضوابط وأدوات
    # القياس) بخيطٍ هو بصمةُ الكشف ⇒ جلستان رفعتا الملفَّ نفسَه وتعثّرت كتابةُ دفترَيهما تتشاركان المحادثة.
    # وبلا خيطٍ يُجاب السؤالُ بلا سجلٍّ سابق ولا يُحفظ (`_run_agent` · `remember`).
    thread = key if memory_path is not None else None

    # **والذاكرةُ في مكوّنها (قرار 98ب · شرط ١ و٢):** السجلُّ **رسائلُ** خيطٍ في الحافظة بمعرّف
    # الكشف (`_ledger_key` = بصمةُ الكشف — ومصدرُها واحدٌ مع مفتاح الدفتر)، والنطاقُ يُسمّى.
    # و`history_pairs` **محذوفة** (لا طريقان) — فالمُدخلُ الوحيدُ للنموذج سؤالُ هذه اللحظة.
    # **والنموذجُ لا يكتب الذاكرة** (R99-1): نداؤه بلا حافظة، والكتابةُ وحدَها هنا في `remember`.
    # **وعددُ صفحات المستند يُمرَّر إلى الحاجز (R115-7/R117-2):** من يعرف عددَ الصفحات هو من حمّل
    # الكشف ⇒ فقراءةُ الصفحات من الحالة، وإلّا من عدد صفحات الصفوف، وإلّا **يُعلَن الغياب** (كما في
    # نصّ النطاق) ولا يُدَّعى انتهاءُ الكشف. **وهذا هو الشقُّ الغائب الذي قاسه المدقّق:** `classify`
    # كان يقبل `n_pages` ولا مُنادٍ يمرّره ⇒ فالنصُّ يقول للمستخدم «لم تُقرأ سطورُ ٧٠٠ بعد» عن
    # صفحةٍ لا وجودَ لها في كشفٍ من ٦٢٩ صفحة.
    res = answer_question(sess.state["store"], q,
                          rows=None if ledger_path else sess.state.get("rows"),
                          chunks=sess.state.get("chunks"),
                          footers=None if ledger_path else sess.state.get("footers"),
                          thread_id=thread, scope=_scope_text(sess),
                          n_pages=_scope_n_pages(sess, sess.state.get("rows") or []),
                          ledger_path=ledger_path, memory_path=memory_path, llm=llm)
    rows_now = sess.state.get("rows") or []
    # **وخريطةُ الصفحة تُبنى برقم الصفّ نفسه** الذي تحمله الأدوات (`seq`) — لا بترتيب العرض (R130).
    page_of = {int(r.get("seq") or i): r.get("page") for i, r in enumerate(rows_now, start=1)}
    verdicts = sess.state.get("verdicts") or {}
    displayed = render_answer_text(res, page_of, verdicts)
    history.append({"role": "assistant", "content": displayed})
    # **والحفظُ عند بوّابة العرض — موضعُ الكتابة الواحد** (R99-1 · قرار 98ب · تصحيحُ مقعد المواصفة):
    # تُحفظ **التبادلَ المقبولَ وحدَه**: سؤالُ المستخدم كما سأله، و**الجوابَ المعروضَ** بحرفه —
    # وبراياتِه التي تُضاف هنا (تعذُّرُ الأدوات · «رقمٌ بلا شاهد»). فالمحفوظُ = ما رآه المستخدم
    # بالبناء، لا نصُّ النموذج ثمّ يُعرض غيرُه. ووحدتُه سؤالُ المستخدم ⇒ **دورةٌ واحدةٌ** لكلّ سؤال
    # (لا المحاولةَ المرفوضة، ولا نصفَ سؤالٍ مركّب، ولا توجيهَ «استخدم أداة»).
    remember(thread, q, displayed, memory_path=memory_path)
    # **والتبادلُ يُسجَّل في القاعدة أيضًا (R130):** قصدُ «الأسئلة المسجَّلة» يعرض ما سُئل فعلًا،
    # وأدلّتُه صفوفُ الأثر — لا رسائلُ الحافظة (وهي مقصوصةٌ إلى ثلاثِ دورات).
    _record_qa_row(sess, res, q, displayed)
    sources_md = "\n".join(
        f"- {s['chunk_id']} (صفحة {s['page']}، صفوف {s['row_start']}–{s['row_end']})"
        for s in res.sources)
    mode = render_evidence_mode(res)
    if mode == "none":
        # Tools failed: the panel is emptied ON PURPOSE. Filling it from the
        # model's own citations puts confident evidence under an answer that
        # was never computed (audit P2-10).
        return (history, sources_md, pd.DataFrame(),
                _note_update("⛔ لا أدلة: تعذّرت الأدوات — هذا الجواب لم "
                             "يُحسَب من الكشف (أُفرغت اللوحة عمداً)."))
    if mode in ("typed", "tools"):
        # **نقطةُ `/answer` تُعيد الأثرَ كلَّه كما كانت** (عقدُ المحرّك · مراجعةُ Gemini 2026-12-03)، ومعه عمودُ
        # «بُني عليه الجواب» ⇒ الواجهةُ (Gradio اليوم وReact غدًا) تختار «ما بُني عليه» أو «كلَّ ما فحصه» محليًّا.
        df, note = (_typed_evidence(sess, res) if mode == "typed" else
                    _evidence_from_numbers(sess, res.used_row_nos,
                                           keep=set(getattr(res, "computed_row_nos", None) or [])))
        _store_evidence_views(sess, res, df, note)
        return history, sources_md, _evidence_table(df), _note_update(note)
    # **جوابٌ نصّيٌّ بلا أدوات** (مراجعةُ Gemini، الجولة ٣): اللوحةُ المرئيّةُ تُبنى من حالة الجلسة، فما لم يُحفظ هنا
    # لا يظهر — وكانت صفوفُ هذا الجواب تختفي. تُحفظ بملاحظةٍ صادقة: لم يحسب شيئًا، وهذه صفوفٌ ذكرها أو صفحاتٌ بحث فيها.
    df = _evidence_rows(sess, res.answer, res.sources)
    _store_fallback_views(sess, df)
    return history, sources_md, _evidence_table(df), _note_update(
        (sess.state.get("evidence_views") or {}).get("shown", ""))


FALLBACK_NOTE = "◽ لم تُستعمل أدواتُ الحساب في هذا الجواب — المعروضُ ({n}) ممّا ذكره نصُّه أو وُجد في صفحات البحث، لا ممّا حُسب منه."


def _store_fallback_views(sess, df: pd.DataFrame) -> None:
    """أدلّةُ الجواب النصّيّ في حالة الجلسة — العرضان واحد، فلا خانةَ «كل ما فحصه»."""
    if df is None or df.empty or "#" not in df.columns:
        return
    nos = [int(n) for n in df["#"] if not (isinstance(n, float) and pd.isna(n))]
    note = FALLBACK_NOTE.format(n=_n_rows_ar(len(nos)))
    sess.state["evidence_views"] = {"shown": note, "all": note, "df": df, "shown_nos": nos, "all_nos": nos}


#: عمودُ دور الصفّ في جدول الأدلّة — يقرؤه العرضُ المضغوط ويختار به.
BUILT_COL = "بُني عليه الجواب"


def _evidence_shown_nos(res) -> tuple[list[int], list[int]]:
    """الصفوفُ التي بُني عليها الجوابُ افتراضًا، إلى جانب كامل الأثر المفحوص."""
    used = list(getattr(res, "used_row_nos", None) or [])
    cited = set(getattr(res, "cited_row_ids", None) or [])
    if not used:                                   # بلا أثر: الاستشهاداتُ بلفظها (`_typed_evidence`)
        used = sorted(cited)
    used_set = set(used)
    tools_used = set(getattr(res, "tools_used", None) or [])
    witnessed_cited = cited & used_set
    if tools_used and not (tools_used & COMPUTING_TOOLS) and witnessed_cited:
        shown = sorted(witnessed_cited)
    else:
        shown = sorted((cited | set(getattr(res, "computed_row_nos", None) or [])) & used_set) or used
    return shown, used


def _store_evidence_views(sess, res, df: pd.DataFrame, note: str) -> None:
    """**ما بُني عليه الجواب افتراضًا، و«كلُّ ما فحصه» بطلب (قرارُ المالك 2026-12-02).**

    الأثرُ كلُّه كان يُعرض فرأى المستخدمُ صفوفَ بحثٍ لا علاقة لها بالجواب؛ وعرضُ الاستشهاد وحده يُعيد عطبَ
    بروفة CP1 («عبر 4 حركات» تحتها ثلاث). فالمعروضُ = (ما استشهد به ∪ ما دخل في الحساب) ∩ الأثر
    (`computed_row_nos`). **وتحذيرُ الاستشهاد بلا شاهد يبقى في الملاحظتين** (بوّابةُ أ-٤ — مراجعةُ Gemini).
    """
    shown, used = _evidence_shown_nos(res)
    if df is not None and not df.empty and "#" in df.columns:
        df.insert(1, BUILT_COL, ["✓" if int(n) in set(shown) else "" for n in df["#"]])
    warn = ""
    if getattr(res, "unsupported_citations", None):
        warn = " · ⚠ استشهادٌ بلا شاهدِ أثر: " + ", ".join(f"صف {n}" for n in res.unsupported_citations)
    n_used = len(set(used))
    if len(shown) < n_used:
        s_note = (f"◽ {_n_rows_ar(len(shown))} بُني عليها الجواب، وفحص الوكيلُ {_n_rows_ar(n_used)} ليصل إليها "
                  f"— «اعرض كل ما فحصه» يُظهرها.{warn}")
    else:
        s_note = note
    sess.state["evidence_views"] = {"shown": s_note, "all": note, "df": df,
                                    "shown_nos": shown, "all_nos": used}


def _evidence_table(df: pd.DataFrame):
    """لوحةُ الأدلّة في عرض صندوقها: أعمدتُها تتغيّر (عمودُ الاستشهاد حين يكون) ⇒ تُعطى حصصُها مع قيمتها من الموضع الواحد."""
    if df is None or df.empty:
        return df
    return gr.update(value=df, column_widths=render_column_widths(list(df.columns)))


def _page_rows_df(sess, hit):
    """One page's rows with GLOBAL # — same numbers the tools cite and the
    main table shows (real النوع + مدين/دائن split via the shared builder)."""
    rows = sess.state.get("rows") or []
    pairs = [(int(r.get("seq") or i), r) for i, r in enumerate(rows, start=1)
             if r["page"] == hit["page"]]
    verdicts = sess.state.get("verdicts") or {}
    return pd.DataFrame([_row_record(i, r, verdicts) for i, r in pairs])


ABOUT = """# عن المشروع

**المعمارية:** ثلاث طبقات —
1. **قراءة:** مسح ضوئي → نسخ حرفي بالأرقام الهندية (VLM) → تطبيع حتمي للأعداد
2. **تحقق:** كل حركة مشتقة حسابياً من فرق الأرصدة — **السلسلة الرصيدية هي الحَكَم**، والصفوف الشاذة تُعلَّم لا تُخفى — و**أوراكل الفوتر**: إجماليات كل صفحة المطبوعة (مدين/دائن/الرصيد) تُطابَق آلياً مع مجموع السلسلة، فهو الحارس الخارجي ضد انزياح موحّد يمرّ «نظيف السلسلة»
3. **فهم:** استرجاع عربي (FAISS + e5) + **أدوات حتمية** (LangChain) — النموذج يستدعي ويصوغ، ولا يحسب أبداً

**النطاق الحالي — بصدق:** كشوف **مصرف الراجحي** فقط · العيّنة التجريبية 10 صفحات، والكشف المرجعي الممسوح 629: **614 صفحة مطابقة بإطارها المطبوع** (وهي القراءةُ التي يقرأ بها هذا التطبيق)، **وأربعٌ تخالف إطارها بأسمائها** (94 · 141 · 310 · 595) · **4 فجوة في الترقيم** (427 · 626 أوراقٌ غائبة من المسح نقصها مقيس · و490 · 596 رقمُ الصفحة قبلهما قُرئ «1»، ولا ورقةَ غائبة) · **3 غير محسومة** (173 · 485 · 603) · **4 بلا سطر إجماليات مطبوع** (172 · 484 · 602 · 629) — أي أن **كل صفحة محسوبة**، بلا ادعاء تغطية كاملة قبل اجتياز البوابات.

{privacy}

**الإصدار:** دفتر الأستاذ — ورق دافئ، حبر زمردي، إبر نحاسية، وختم التدقيق.
"""

# **قاعدةُ الخصوصية لكلّ سطحٍ بما بُني فيه (المرحلة ١ · شرطُ CP1 · G3 البند ٣):** النصُّ القديم كان يقول
# «العرضُ العامّ يعمل بفيكسترة اصطناعية فقط» — وهو البندُ الذي أعاد المالكُ كتابتَه (2026-10-28 ⇒ (ب)).
# **والأرقامُ لا تُكتب بيد:** دقائقُ المرفوع من `DELETE_CACHE` نفسِه، والساعةُ يقابلها ضابطٌ بقيمة Gradio
# المثبَّتة (`tests/test_public_session.py`) — فتغييرُ أحدهما يُسقط الضابطَ قبل أن يكذب النصّ.
PRIVACY_LOCAL = """**قاعدة الخصوصية:** القراءة تعمل عبر خدمة سحابية (VLM) — لا ترفع كشفاً حقيقياً إلا إذا قبلت بمعالجته على السحابة.

**وأين تعيش بياناتك (R130):** جدولُ الحركات وأحكامُ الصفحات والمحادثةُ تُحفظ في **قاعدة SQLite واحدة على جهازك** داخل مجلّد بيانات المستخدم (`~/Library/Application Support/rajhi-rag` على macOS) — **لا تدخل المستودع ولا تُرفع**، وزرُّ «احذف بيانات هذا الكشف» يمحو القاعدةَ ومحادثتَها وملفّاتها ويترك صفرَ ملفّ.
"""

PRIVACY_PUBLIC = f"""**قاعدة الخصوصية — هذا السطحُ العامّ:**
- **مفتاحُك وحدَه:** تُقرأ صفحاتُ كشفك ويُجاب عن أسئلتك **بمفتاح OpenRouter الذي تضعه أنت** — ولا يقرأ هذا السطحُ بأيّ مفتاحٍ غيره. ومفتاحُك يُستعمل في جلستك وحدها، **ولا يُحفظ ولا يُسجَّل**.
- **القراءةُ سحابيّة:** صورُ صفحاتك تُرسل إلى نموذج رؤيةٍ عبر OpenRouter بمفتاحك — لا ترفع كشفًا إلا إن قبلت ذلك.
- **جلستُك لك وحدك:** دفترُ كشفك ومحادثتُه ونسخُ العرض في **مجلّدٍ مؤقّتٍ لجلستك وحدها** — لا تراها جلسةُ زائرٍ آخر ولو رفع الكشفَ نفسَه.
- **متى تُحذف:** بعد أن تُغلق الصفحة تُحذف كلُّها **خلال ساعةٍ من آخر قراءةٍ أو سؤالٍ لك** (المهلةُ التي يمنحها Gradio لعودتك). وزرُّ «احذف بيانات هذا الكشف» يحذف دفترَه ومحادثتَه ونسخَ عرضه **فورًا**.
- **ملفُّ الـPDF المرفوع:** يُحذف **خلال {(DELETE_CACHE[0] + DELETE_CACHE[1]) // 60} دقيقةً من رفعه** بحذف الحافظة بعمرها — لا مع الجلسة، لأنّ رفعَين متطابقين يتشاركان نسخةً واحدة.
- **لا سجلّ:** لا يُكتب محتوى كشفك ولا مفتاحُك في أيّ سجلّ.
"""

ABOUT = ABOUT.format(privacy=PRIVACY_PUBLIC if SURFACE == "public" else PRIVACY_LOCAL)

def _ledger_rows(sess) -> list:
    """صفوفُ الدفتر = **صفوفُ العقد** (`sess.state["rows_contract"]`) — لا سطحُ العرض (R98-1).

    سطحُ العرض بلا رقم صفّ ولا حقول العقد ⇒ كان «ابنِ الدفتر» يسقط بـ`IntegrityError … row_no` (كما سقط
    زرُّ Excel قبل ٩٧). وزرُّ Excel يكتب الدفترَ من صفوف العقد نفسِها ⇒ مصدرٌ واحدٌ للزرّين.
    """
    return sess.state.get("rows_contract") or []


def _ledger_key(sess) -> str:
    """مفتاحُ الدفتر: من **بصمة الكشف** (`sess.state["source_sha"]`) ⇒ الكشفُ نفسُه يُعطي المفتاحَ نفسَه.

    **وبعد إعادة التشغيل لا بصمةَ في الذاكرة (R130):** يُقرأ المؤشّرُ النشِط من مجلّد بيانات
    المستخدم — فتعرف الواجهةُ أيَّ قاعدةٍ تفتح، ويعمل تنزيلُ المحادثة والأسئلةُ بلا حالةٍ حيّة.
    """
    # **الموضعُ الواحد (R132-2):** الهويّةُ من بايتات الملفّ التي حسبها مسارُ القراءة؛ وبعد إعادة
    # التشغيل لا بايتاتَ في الذاكرة ⇒ المؤشّرُ النشِط. ولا مفتاحَ مُصطنعًا من عددِ صفحات.
    sha = sess.state.get("source_sha")
    if sha:
        return _ledger.statement_key(sha)
    return _ledger_ui.active_key(sess.home) or ""


def _memory_path(sess):
    """ملفُّ `SqliteSaver` = **قاعدةُ الكشف نفسُها** — أو `None` إن لم تُقرأ بعد (لا ملفَّ يُنشأ).

    **ويُتحقّق من قابليّتها للقراءة قبل تسليمها للحافظة:** قاعدةٌ v1 (قديمة) أو تالفةٌ لا يُضاف إليها
    مخطَّطُ الحافظة، بل تُترك لإعادة القراءة.
    """
    key = _ledger_key(sess)
    if not key:
        return None
    path = _ledger_ui.ledger_file(sess.home, key)
    if not path.exists():
        return None
    # **قراءةٌ خفيفةٌ للترقيم لا فتحٌ كامل:** `read_ledger` يُنفّذ المخطَّطَ كلَّه (كتابةً) في كلّ
    # سؤال؛ والفحصُ هنا لا يحتاج إلا `user_version` — فقاعدةٌ v1 (أو غيرُ مرقَّمة) تُترك للتشخيص.
    import sqlite3                                                 # noqa: PLC0415

    try:
        c = sqlite3.connect(str(path))
        try:
            ver = int(c.execute("PRAGMA user_version").fetchone()[0])
        finally:
            c.close()
    except sqlite3.DatabaseError:
        return None
    return path if ver == _ledger.SCHEMA_VERSION else None


def _delete_display_copies(sess) -> str:
    """**يحذف نسخَ العرض التي أنتجتها هذه الجلسة وحدَها، ويعدّ ما حذفه وما بقي (R131-10 · المرحلة ١).**

    الصورُ والإكسلُ والمحادثةُ المنزَّلة تحمل بياناتِ كشف. كان الحذفُ بـ`delete_files_created_by_app(demo,
    None)` — دالّةُ المكتبة التي تمرّ على `demo.temp_file_sets` **لكلّ الجلسات** ⇒ على السطح العامّ يمحو
    حذفُ زائرٍ نسخَ عرضِ زائرٍ آخر (قِيس في `tests/test_public_session.py`). فالمكتبةُ لا تخدم الحذفَ
    لجلسةٍ واحدة، **وهذا سببُ البناء هنا مع قياسه**: كلُّ نسخةٍ تُسجَّل في جلستها عند إنشائها
    (`_cache_path`) وتُحذف معها. **والعدُّ قبلُ وبعدُ في السطر نفسِه** — لا «صفرُ ملفّ» بلا عدّ.
    """
    before = len(sess.files)
    removed, left = sess.drop_files()
    failure = f"⚠ تعذّر حذفُ {left} من نسخ العرض المؤقّتة · " if left else ""
    return f"{failure}نسخُ العرض المؤقّتة: حُذف **{removed}** من **{before}** · بقي **{left}**"


def _delete_statement_click(sess=None):
    """**زرُّ الحذف الظاهر (R130):** يمحو القاعدةَ ومحادثتَها وملفّاتِها، ويعدّ ما حذفه وما بقي.

    **والترتيبُ مقصود:** إغلاقُ الحافظة (`qa.reset_memory`) **قبل** الحذف — متّصلٌ مفتوحٌ يُعيد إنشاء
    `-wal` بعد إزالة الملفّ. ثمّ يُمسح المؤشّر وتُفرَّغ الحالةُ والأسطح. ويُعاد عدُّ ما حُذف.
    """
    from statement_qa.qa import reset_memory

    if not isinstance(sess, Session):
        return ("**لا كشفَ في هذه الجلسة — لم يُحذف شيء.**",
                gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(), gr.update())
    key = _ledger_key(sess)
    path = _ledger_ui.ledger_file(sess.home, key) if key else None
    # **الحذفُ تحت قفل المهمّة نفسِه (R131-5):** كان يزيل ملفَّ القفل بلا شرط، فيأخذه مَن بعده
    # وقراءةٌ جاريةٌ ما زالت تعمل ⇒ مهمّتان وكتابةٌ تُعيد البيانات بعد «حُذفت». والعقدُ: إن كان
    # تشغيلٌ جارٍ **لا يُحذف شيء** ويُقال ذلك؛ وملفُّ القفل ليس بياناتِ كشفٍ فلا يُحسب في «صفر ملفّ».
    try:
        with job_lock(_lock_path(sess)):
            if path is not None:
                reset_memory(path)
            got = _ledger_ui.delete(sess.home, key)
            display = _delete_display_copies(sess)
            sess.state.clear()
    except JobBusyError:
        return ("**لم يُحذف شيء — يوجد تشغيلٌ جارٍ الآن.** انتظر انتهاءه ثمّ أعد المحاولة.",
                gr.update(), gr.update(), gr.update(), gr.update(), gr.update(),
                gr.update(), gr.update(), gr.update())
    return (f"{got['message']}\n\n{display}", "", pd.DataFrame(), _kpi_html(0, 0, 0, None), [],
            "", "", pd.DataFrame(), _hide_note())


def _conversation_export(sess=None) -> tuple[str | None, str]:
    """**تنزيلُ المحادثة (البند ١٠ · وإصلاحُ R131-6):** سؤالٌ وجوابٌ وأدلّةٌ من **القاعدة**، في
    **مصنَّف Excel** بكاتبٍ منظَّم (`openpyxl`) — لا جدولَ Markdown يُبنى باليد.

    **العِلّة المقيسة (مراجعة ١٣١):** الجدولُ اليدويّ كان يستبدل `|` بـ`/` (فيغيّر الوصف) **ولا
    يهرّب سطرًا جديدًا** ⇒ في كشف المالك ٣٨٨٣ وصفًا من ٥٨٠٩ فيه سطرٌ جديد (v1) و٥١٨٦ (v2) ⇒ يكاد
    كلُّ دليلٍ ينكسر. والآن كلُّ خليّةٍ نصٌّ كما هو، حرفًا بحرف.

    والقراءةُ من `qa` + `qa_evidence` + `rows_verified` (لا من رسائل الحافظة): الرسائلُ تُقصّ إلى
    نافذةِ ثلاثِ دورات، والسجلُّ المقصودُ «ما سُئل فعلًا» يبقى كاملًا. فالحذفُ/إعادةُ التشغيل لا
    يقطعان التنزيل.
    """
    key = _ledger_key(sess) if isinstance(sess, Session) else ""
    if not key:
        return None, "**لا كشفَ بعد** — اقرأ كشفًا أو افتح قاعدةً محفوظة."
    path = _ledger_ui.ledger_file(sess.home, key)
    try:
        conn = _ledger.read_ledger(path)
    except _ledger.LedgerUnavailable as e:
        return None, f"**تعذّر فتحُ القاعدة — {e}**"
    try:
        qa_rows = conn.execute(
            "SELECT q.id, q.asked_at, q.question, q.answer, q.refused FROM qa q ORDER BY q.id"
        ).fetchall()
        if not qa_rows:
            return None, "**لا محادثةَ مسجَّلةً بعد** في هذا الكشف."
        evidence = {}
        for r in qa_rows:
            evidence[r["id"]] = conn.execute(
                "SELECT v.pg, v.row_no, v.desc, v.movement FROM qa_evidence e "
                "JOIN rows_verified v ON v.id = e.row_id WHERE e.qa_id = ? ORDER BY v.pg, v.row_no",
                (r["id"],)).fetchall()
    finally:
        conn.close()
    from openpyxl import Workbook                     # noqa: PLC0415 — كاتبٌ منظَّم، تبعيّةٌ قائمة
    from tools.to_xlsx import write_sheet             # noqa: PLC0415 — **الكاتبُ الواحد** (R133-3)

    wb = Workbook()
    ws = wb.active
    ws.title = "المحادثة"
    ws.sheet_view.rightToLeft = True
    # **نفسُ كاتب الدفتر** (الترويسةُ والتنسيقُ وتثبيتُ «النصُّ نصٌّ» في `write_sheet` وحدَه):
    # نسخةٌ ثانيةٌ من الحلقة تعني أن يُصلَح `=` في موضعٍ ويبقى مفتوحًا في الآخر.
    write_sheet(ws, ["#", "التاريخ", "السؤال", "الجواب", "امتناع"],
                [[r["id"], r["asked_at"], r["question"], r["answer"] or "",
                  "نعم" if r["refused"] else ""] for r in qa_rows],
                [6, 20, 60, 60, 8])
    ws2 = wb.create_sheet("الأدلّة")
    ws2.sheet_view.rightToLeft = True
    write_sheet(ws2, ["سؤال", "صفحة", "صفّ", "البيان", "المبلغ"],
                [[qid, e["pg"], e["row_no"], e["desc"] or "", e["movement"] or ""]
                 for qid, rows in evidence.items() for e in rows],
                [8, 8, 8, 50, 12])
    with tempfile.TemporaryDirectory(prefix="rajhi_chat_") as work:
        out = Path(work) / "conversation.xlsx"
        wb.save(out)
        kept = _cache_path(sess, conv_file, out)
    return kept, (count_ar(len(qa_rows), "سؤالٌ واحدٌ وجوابُه", "سؤالان وجواباهما", "{n} أسئلةٍ وأجوبتُها",
                           "{n} سؤالًا وأجوبتُها") + " · ملفّ Excel (ورقةُ المحادثة وورقةُ الأدلّة)")


def _record_qa_row(sess, res, question: str, displayed: str) -> None:
    """يسجّل السؤالَ والجوابَ وأدلّةَ الأثر في `qa`/`qa_evidence` — **وقصدُ «الأسئلة المسجَّلة»** يقرؤه.

    **العِلّة:** `record_qa` كانت **صفرَ مُنادٍ** (قِيس في مراجعة ١٣٠) ⇒ فالقصدُ يعرض فراغًا أبدًا.
    والصفوفُ المسجّلة هي **ما بنى الجواب** (`used_row_nos`) لا ما ذكره النثر. وأرقامُ الصفوف
    العامّةُ تُترجَم إلى `(pg, row_no)` من نفسِ ترتيب الحالة (وهو ترتيبُ `seq` في القاعدة).
    """
    key = _ledger_key(sess)
    path = _ledger_ui.ledger_file(sess.home, key) if key else None
    if path is None:
        return
    try:
        conn = _ledger.open_ledger(path)      # **كتابةٌ**: `record_qa` يُدرج — لا يُفتح للقراءة وحدها
    except _ledger.LedgerUnavailable:
        return
    try:
        # **الترجمةُ من صفوف العقد لا من سطح العرض:** العرضُ بلا `row_no`، والعقدُ يحمله؛ والصفّان
        # متوازيان بالبناء (`_view_rows(contract)`) ⇒ فالمؤشّرُ نفسه.
        contract = sess.state.get("rows_contract") or []
        if render_evidence_mode(res) == "none":
            nos = []
        else:
            nos, _ = _evidence_shown_nos(res)
        pairs = [(contract[n - 1].get("page"), contract[n - 1].get("row_no"))
                 for n in nos if 1 <= n <= len(contract)]
        ids = _ledger.row_ids_for(conn, pairs)
        import datetime as _dt

        _ledger.record_qa(conn, _dt.datetime.now().isoformat(timespec="seconds"),
                          question, displayed, ids, refused=bool(res.refused))
    finally:
        conn.close()


# **عقدُ المحرّك (المرحلة ١ · `docs/CP1_STEPS.md` خ١ · يُجمَّد عند CP1):** النقاطُ التي تناديها واجهةُ React عبر
# عميل Gradio لها أسماءٌ ثابتةٌ ووصفٌ في صفحة الـAPI، وكلُّ توصيلٍ آخر (إظهارُ زرّ · مسحُ أسطح · فتحُ الجلسة)
# خاصّ (`api_visibility="private"`): لا يظهر في الصفحة ولا تناديه مكتباتُ العميل. **والخاصُّ ليس حاجزَ أمان:**
# الواجهةُ نفسُها تناديه، فلا يُخبَّأ خلفه ما يحتاج حماية. والقائمةُ يحرسها `tests/test_engine_api.py`.
def _loaded_view(sess=None):
    """أسطحُ الكشف (المؤشّرات · الفلترة · الجدول · الصفحات) تظهر حين يكون في الجلسة كشفٌ مقروء،
    وتختفي قبله وبعد حذفه — فلا تُعرض أسطحٌ فارغةٌ تملأ الشاشة (إعادةُ التصميم 2026-10-31)."""
    has_rows = bool(isinstance(sess, Session) and sess.state.get("rows"))
    # **وأشهرُ الكشف في قائمة «الشهر»** — تُبنى مع ظهور الأسطح (كشفٌ جديد ⇒ أشهرُه هو).
    return (gr.update(visible=has_rows),
            gr.update(choices=statement_months(sess) if has_rows else [], value=None))


#: **«يحتاج نظرتك» (المرحلة ٢ · النموذجُ الذي أقرّه المالك 2026-12-03):** الصفوفُ المخالفةُ للسلسلة تُسمّى
#: في قائمةٍ قصيرةٍ أعلى الصفحة بسببها، بدل أن يبحث عنها المستخدمُ في الجدول. وسطرُ الإجماليات ليس منها.
_LOOK_CAP = 5


def _suspect_nos(sess) -> list[int]:
    """أرقامُ الصفوف (`seq`) التي خالفت السلسلة **وهي حركة** — العدُّ نفسُه الذي تقوله شهادةُ القراءة."""
    if not isinstance(sess, Session):
        return []
    rows = sess.state.get("rows") or []
    return [int(r.get("seq") or i) for i, r in enumerate(rows, start=1)
            if not r.get("ok") and _is_movement(r)]


def needs_look_html(sess=None) -> str:
    """قائمةُ «يحتاج نظرتك»: لكلّ صفٍّ رقمُه وصفحتُه وتاريخُه ومبلغُه **وسببُه بلغة المستخدم**.

    فارغةٌ ⇒ نصٌّ فارغ (لا بطاقةَ تقول «لا شيء» فوق شهادةٍ قالته).
    """
    import html as _html   # noqa: PLC0415

    nos = _suspect_nos(sess)
    if not nos:
        return ""
    rows = sess.state.get("rows") or []
    by_seq = {int(r.get("seq") or i): r for i, r in enumerate(rows, start=1)}
    verdicts = sess.state.get("verdicts") or {}
    items = []
    for n in nos[:_LOOK_CAP]:
        rec = _row_record(n, by_seq[n], verdicts)
        amount = rec.get("مدين") or rec.get("دائن") or "—"
        desc = (rec.get("الوصف") or rec.get("النوع") or "").strip()
        items.append(
            f'<li><b>صفّ {n}</b> · صفحة {_html.escape(str(rec.get("الصفحة", "")))}'
            f' · <span class="num">{_html.escape(str(rec.get("التاريخ", "")))}</span>'
            f' · <span class="num">{_html.escape(str(amount))}</span>'
            + (f' · {_html.escape(desc[:60])}' if desc else "")
            + '<small>المبلغُ المقروء لا يساوي فرقَ الرصيد قبله وبعده. قارنه بالورق قبل الاعتماد عليه.</small></li>')
    more = (f'<p class="more">و{_n_rows_ar(len(nos) - _LOOK_CAP)} أخرى — «اعرضها في الكشف» يُظهرها كلَّها.</p>'
            if len(nos) > _LOOK_CAP else "")
    return (f'<div class="needs-look"><h3>⚠ يحتاج نظرتك ({_n_rows_ar(len(nos))})</h3>'
            f'<ul>{"".join(items)}</ul>{more}</div>')


def rows_by_number(nos, sess=None) -> pd.DataFrame:
    """صفوفُ الكشف بأرقامها (`seq`) بشكل الجدول الرئيس نفسه — لـ«اعرضه في الكشف»."""
    if not isinstance(sess, Session):
        return pd.DataFrame()
    rows = sess.state.get("rows") or []
    want = {int(n) for n in (nos or [])}
    verdicts = sess.state.get("verdicts") or {}
    return pd.DataFrame([_row_record(int(r.get("seq") or i), r, verdicts)
                         for i, r in enumerate(rows, start=1) if int(r.get("seq") or i) in want])


def _start_view(sess=None):
    """بعد التحميل: بطاقتا البدء تُطويان ويظهر «اقرأ كشفًا آخر»؛ وقبله (أو بعد الحذف) العكس."""
    has_rows = bool(isinstance(sess, Session) and sess.state.get("rows"))
    return gr.update(visible=not has_rows), gr.update(visible=has_rows)


def _look_view(sess=None):
    """بطاقةُ «يحتاج نظرتك» وزرُّها يظهران معًا حين يكون في الكشف ما يحتاج نظرة."""
    body = needs_look_html(sess)
    return gr.update(value=body, visible=bool(body)), gr.update(visible=bool(body))


def show_suspects_in_table(sess=None):
    """«اعرضها في الكشف»: الجدولُ يعرض الصفوفَ المحتاجةَ نظرةً وحدَها، **وشارةٌ فوقه تقول ذلك**
    (مراجعةُ Gemini 2026-12-03: كان الجدولُ يقصر بلا إشارة)، و«عرض الكل» يُعيده."""
    nos = _suspect_nos(sess)
    return rows_by_number(nos, sess), _table_badge(f"الصفوفُ التي تحتاج نظرتك ({_n_rows_ar(len(nos))})")


def show_evidence_in_table(show_all: bool = False, sess=None):
    """«اعرضها في الكشف» تحت الجواب: صفوفُ الأدلّة المعروضة نفسُها في الجدول الرئيس، مع شارةٍ تقول ذلك."""
    views = (sess.state.get("evidence_views") if isinstance(sess, Session) else None) or {}
    nos = views.get("all_nos" if show_all else "shown_nos") or []
    what = "كلُّ ما فحصه الوكيل" if show_all else "الصفوفُ التي بُني عليها آخرُ جواب"
    return rows_by_number(nos, sess), _table_badge(f"{what} ({_n_rows_ar(len(nos))})")


def evidence_list_html(df, only=None) -> str:
    """لوحةُ الأدلّة **قائمةً مضغوطة** بجانب المحادثة: الجدولُ الكامل بأعمدته لا يُقرأ في عمودٍ ضيّق
    (مقيس 2026-12-03: عناوينُ تتكسّر حرفًا حرفًا). تُبنى على الخادم من حالة الجلسة — لا من جدولٍ يعود من المتصفّح."""
    import html as _html   # noqa: PLC0415

    if df is None or not hasattr(df, "iterrows") or len(df) == 0:
        return ""
    keep = set(int(n) for n in only) if only is not None else None
    items = []
    for _i, r in df.iterrows():
        if keep is not None and int(r["#"]) not in keep:
            continue

        def get(k, r=r):
            v = r[k] if k in r.index else ""
            return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)

        debit, credit = get("مدين").strip(), get("دائن").strip()
        amount = (f'<span class="amt out">{_html.escape(debit)} مدين</span>' if debit else
                  f'<span class="amt in">{_html.escape(credit)} دائن</span>' if credit else "")
        mark = ' <span class="cited" title="استشهد به الجواب">✓</span>' if get("استشهد به الجواب") else ""
        flag = ' <span class="flag">⚠</span>' if "مشبوه" in get("الحالة") or "⚠" in get("الحالة") else ""
        items.append(f'<li><b>صفّ {_html.escape(get("#"))}</b>{mark}{flag} · '
                     f'<span class="num">{_html.escape(get("التاريخ"))}</span> · '
                     f'{_html.escape(get("الوصف")[:70])} {amount}</li>')
    return f'<ol class="evidence-list">{"".join(items)}</ol>' if items else ""


def evidence_panel(show_all: bool = False, sess=None):
    """لوحةُ الأدلّة المرئيّة من حالة الجلسة: القائمة · الملاحظة · خانة «كل ما فحصه» · ظهورُ اللوحة."""
    views = (sess.state.get("evidence_views") if isinstance(sess, Session) else None) or {}
    df = views.get("df")
    if df is None or df.empty:
        return "", _hide_note(), gr.update(visible=False, value=False), gr.update(visible=False)
    n_all, n_shown = len(views.get("all_nos") or []), len(views.get("shown_nos") or [])
    body = evidence_list_html(df, None if show_all else views.get("shown_nos"))
    toggle = gr.update(visible=n_all > n_shown, value=bool(show_all),
                       label=f"اعرض كل ما فحصه ({_n_rows_ar(n_all)})")
    return (body, _note_update(views["all" if show_all else "shown"]), toggle, gr.update(visible=bool(body)))


def _table_badge(text: str = ""):
    """شارةٌ فوق الجدول حين يكون مقصورًا («اعرضها في الكشف») — فلا يظنّ المستخدمُ أنّ بقيّةَ الكشف اختفت."""
    if not text:
        return gr.update(value="", visible=False)
    return gr.update(value=f"🔎 **يعرض الجدولُ الآن:** {text} — «عرض الكل» يُعيد الكشفَ كلَّه.", visible=True)


def _example_question(evt: gr.SelectData) -> str:
    """مثالُ سؤالٍ ضُغط في المحادثة الفارغة ⇒ يُوضع في خانة السؤال، والإرسالُ للزائر."""
    return (evt.value or {}).get("text", "")


# **المثالُ الأوّل باسم نوعه (البروفةُ الحيّة 2026-10-31):** «كم مجموع السحوبات في الكشف؟» قرأه النموذجُ سحوباتِ الصراف
# وحدَها — والجوابُ صرّح بذلك، لكنّ المثالَ الذي يضغطه الزائرُ أوّلًا لا يُترك لاحتمالين.
EXAMPLE_QUESTIONS = ["كم مجموع سحوبات الصراف الآلي؟", "ما أعلى رصيدٍ ومتى؟", "ما الصفوف التي تحتاج مراجعة؟"]

with gr.Blocks(title="Bayyino · AI Bank Statement Auditor", delete_cache=DELETE_CACHE, fill_width=True) as demo:
    # **`delete_cache=(600, 600)` (R130-2):** ملفّاتُ الحافظة التي تُنشئها المكوّناتُ من مخرجاتنا
    # (صورُ المعرض · الإكسل · المحادثة) يحذفها **مكوّنُ Gradio** بعد عشر دقائق، وكلَّها عند إغلاق
    # الخادم (`route_utils.create_lifespan_handler`، مقروءٌ من النسخة المثبَّتة) — لا منظّفٌ يدويّ.
    gr.HTML(HERO)
    # **جلسةُ الزائر (المرحلة ١ · شروطُ (ب)):** حالتُه ومجلّدُه في مكوّن حالة الجلسة؛ و`delete_callback`
    # تناديه Gradio حين تحذف حالةَ الزائر — فيُمحى دفترُه ومحادثتُه ونسخُ عرضه معها.
    sess_state = gr.State(None, delete_callback=_end_session)
    # **التخطيطُ (إعادةُ التصميم بقرار المالك 2026-10-31 · المخطّطُ المعتمَد):** طريقان في أعلى «الكشف»،
    # وأسطحُ الكشف بعرض الشاشة بعد التحميل وحدَه، و«اسأل» محادثةٌ بعرض الشاشة. وأُزيلت لوحةُ «دفترُ الكشف —
    # أسئلةٌ بلا نموذج» ونقاطُها الثلاث؛ والقاعدةُ نفسُها باقية: منها تحسب أدواتُ الوكيل، وفيها تُحفظ المحادثة.
    # **الخصوصيةُ علامةُ ثقةٍ في الأعلى لا لوحةٌ مطويّةٌ في الأسفل (ملاحظةُ المالك 2026-12-02):** سطرٌ صغيرٌ
    # يقول الوعدَ، وزرٌّ يفتح تأكيدَ الحذف. **والحذفُ نفسُه بلا تغيير** (R130): تأكيدٌ صريحٌ ثمّ زرّ.
    with gr.Row(elem_classes=["privacy-bar"], equal_height=True):
        gr.Markdown("🔒 **خصوصيتك:** كشفك ومحادثتك لهذه الجلسة وحدها، ويُحذفان عند إغلاقها. "
                    "التفاصيل في «عن المشروع».", rtl=True, elem_classes=["privacy-text"])
        privacy_open = gr.Button("احذف بياناتي الآن", size="sm", variant="secondary", scale=0,
                                 min_width=150, elem_classes=["privacy-btn"])
    with gr.Group(visible=False, elem_classes=["privacy-confirm"]) as privacy_panel:
        # **زرُّ الحذف الظاهر (R130):** داخل تأكيدٍ صريح — لا يُمسح كشفٌ بنقرةٍ عابرة.
        delete_ack = gr.Checkbox(
            label="أؤكّد حذف بيانات هذا الكشف (القاعدة والمحادثة وملفّاتها)",
            value=False)
        with gr.Row():
            delete_btn = gr.Button("احذف بيانات هذا الكشف", variant="stop", size="sm",
                                   interactive=False)
            # **وإلغاءٌ صريح** (مراجعةُ Gemini 2026-12-03): من فتح التأكيدَ فضولًا يغلقه بلا حذف.
            delete_cancel = gr.Button("إلغاء", size="sm", variant="secondary")
    delete_note = gr.Markdown(rtl=True)
    privacy_open.click(lambda: gr.update(visible=True), outputs=privacy_panel, api_visibility="private")
    delete_cancel.click(lambda: (gr.update(visible=False), False), outputs=[privacy_panel, delete_ack],
                        api_visibility="private")
    # **صفحةٌ واحدة بلا تبويبات (المرحلة ٢ · النموذجُ الذي أقرّه المالك 2026-12-03):** الطريقان في الأعلى،
    # ثمّ بعد القراءة: شهادةُ القراءة · «يحتاج نظرتك» · **الكشفُ والمحادثةُ جنبًا إلى جنب** (ويتراصّان على
    # الجوال — `gr.Row` يلفّ أعمدتَه حين يضيق العرضُ عن `min_width`، سلوكُ المكتبة الموثَّق). كان السؤالُ في
    # تبويبٍ والجدولُ في آخر ⇒ لا يرى المستخدمُ الصفَّ الذي يسأل عنه وجوابَه معًا.
    # **بطاقتا البدء تُطويان بعد التحميل** (مراجعةُ Gemini 2026-12-03): كانتا تدفعان الكشفَ والمحادثةَ تحت طيّة
    # الشاشة ⇒ بعد القراءة يظهر زرُّ «اقرأ كشفًا آخر» وحده. وخانةُ المفتاح المخفيّةُ تبقى بقيمتها للأسئلة.
    with gr.Row(equal_height=True) as start_area:
        # **«جرّب الآن» خارج الواجهة التجاريّة** (المالك 2026-12-03: «في المسار التجاري لا أرى لها لزومًا»):
        # البطاقةُ مخفيّةٌ على السطحين، و**النقطةُ `/try_now` باقيةٌ** في عقد المحرّك (الضوابطُ وواجهةُ React).
        # وكانت تَعِد بسؤالٍ «بلا مفتاح» والسؤالُ يُرفض بلا مفتاح — فالوعدُ يُزال معها.
        with gr.Column(scale=1, min_width=280, elem_classes=["start-card", "try"],
                       visible=False) as try_card:
            gr.Markdown("### جرّب كشفًا تجريبيًّا\nكشفٌ اصطناعيّ قُرئ مسبقًا: تصفّحه واسأل عنه، "
                        "بلا مفتاحٍ وبلا كلفة.", rtl=True)
            try_btn = gr.Button("جرّب الآن", variant="primary")
        with gr.Column(scale=2, min_width=320, elem_classes=["start-card"]):
            gr.Markdown("### اقرأ كشفك\n"
                        + (UPLOAD_NOTE_PUBLIC if SURFACE == "public" else UPLOAD_NOTE_LOCAL), rtl=True)
            with gr.Row():
                pdf_in = gr.File(label="١. ملفّ الكشف (PDF)", file_types=[".pdf"],
                                 elem_id="file-panel", height=150, scale=1)
                # **مفتاحُ الزائر (المرحلة ١):** خانةُ كلمة مرور على السطح العامّ وحدَه — تُمرَّر
                # قيمتُها مع كلّ قراءةٍ وسؤال ولا تُحفظ في حالة. **وقبل زرّ القراءة** (ترتيبُ الخطوات).
                key_in = gr.Textbox(label="٢. مفتاحك (OpenRouter)", type="password",
                                    placeholder="sk-or-…", visible=SURFACE == "public",
                                    elem_id="key-in", scale=1,
                                    info="لهذه الجلسة وحدها، لا يُحفظ ولا يُسجَّل.")
            # **الصفُّ الأخير على أرض البطاقة (ملاحظاتُ المالك 2026-10-31):** خانةُ المتابعة ظاهرةٌ بلا طيّ،
            # وزرُّ القراءة تحت المفتاح بمحاذاة «جرّب الآن».
            with gr.Row(elem_classes=["start-actions"]):
                # **خانةُ المتابعة (R131-7):** تعود بقيمتها التصميميّة `False` — التوقّفُ هو
                # الافتراض، والاستبعادُ فعلٌ صريحٌ يُعلَّم فلا يُدفع مقابل كشفٍ ناقصٍ بلا قرار.
                skip_rejected_in = gr.Checkbox(
                    label="متابعة مع استبعاد الصفحات المرفوضة (تُقرأ البقيةُ وتُسمّى المستبعَدة)",
                    value=False, scale=1)
                btn = gr.Button("٣. اقرأ الكشف" if SURFACE == "public" else "٢. اقرأ الكشف",
                                variant="primary", interactive=False, scale=1)
    again_btn = gr.Button("اقرأ كشفًا آخر", size="sm", variant="secondary", visible=False,
                          elem_classes=["again-btn"])
    ticker = gr.Markdown("ارفع ملفّ كشفك وضع مفتاحك، ثمّ اضغط «اقرأ الكشف»." if SURFACE == "public"
                         else "في انتظار الكشف… ارفع ملفاً ثم ابدأ القراءة.",
                         rtl=True, elem_classes=["ticker"])
    # **والبند ١١:** ورسالةٌ بما حدث فعلًا تُعرض بعد القراءة (لا خانةَ صامتة).
    intake_note = gr.Markdown(rtl=True)
    with gr.Column(visible=False) as loaded:
        kpi = gr.HTML("")
        # **«يحتاج نظرتك»:** الصفوفُ المخالفةُ بسببها، وزرٌّ يعرضها في الجدول (لا بحثَ عنها بالعين).
        with gr.Group(visible=False, elem_classes=["needs-look-card"]) as look_card:
            look = gr.HTML("", padding=False)
            look_btn = gr.Button("اعرضها في الكشف", size="sm", variant="secondary",
                                 elem_classes=["look-btn"])
        with gr.Row(equal_height=False, elem_classes=["workbench"]):
            with gr.Column(scale=7, min_width=520, elem_classes=["pane", "pane-table"]):
                gr.Markdown("### الكشف", rtl=True, elem_classes=["pane-title"])
                with gr.Row(equal_height=True):
                    filter_col = gr.Dropdown(choices=list(FILTER_COLUMNS), value="كل الأعمدة",
                                             label="عمود الفلترة", scale=2, min_width=130)
                    filter_value = gr.Textbox(
                        label="القيمة", placeholder="مثال: العمود «النوع» والقيمة «سحب»",
                        rtl=True, scale=3, min_width=160)
                with gr.Row(equal_height=True):
                    # **التاريخ نصًّا بشكل الجدول (ملاحظةُ المالك 2026-12-02):** منتقي `gr.DateTime` كان بطيئَ التنقّل
                    # بين السنين ويرفض بصمتٍ `2013/11/01` ⇒ «الشهر» بنقرةٍ يملأ المدى، والخانتان تقبلان الأشكالَ الشائعة.
                    filter_month = gr.Dropdown(choices=[], value=None, label="الشهر", scale=2,
                                               allow_custom_value=False, min_width=120)
                    filter_from = gr.Textbox(label="من تاريخ", placeholder="مثل 2015/01/01", scale=2,
                                             min_width=120)
                    filter_to = gr.Textbox(label="إلى تاريخ", placeholder="مثل 2015/12/31", scale=2,
                                           min_width=120)
                    filter_clear = gr.Button("عرض الكل", size="sm", scale=1, min_width=90, elem_classes=["filter-clear"])
                # **الجدولُ في عرض صندوقه (خيارا المكتبة `column_widths` و`wrap`):** حصصُ الأعمدة من `render.column_widths`
                # والبيانُ يلتفّ — قِيس قبلُ ١٥٧٣ في ١٤٧٢ (تمريرٌ جانبيٌّ دائم)، وبعدُ ١٣٧٤ في ١٣٧٦ على عرض ١٤٤٠.
                table_badge = gr.Markdown(visible=False, rtl=True, elem_classes=["table-badge"])
                # **تلميحُ التمرير على الجوال** (مراجعةُ Gemini): أعمدةُ المبالغ تختفي يسارًا بلا إشارة ⇒ سطرٌ يظهر على الجوال وحده.
                gr.Markdown("↔ اسحب الجدول أفقيًّا لترى المبالغ والرصيد.", rtl=True, elem_classes=["swipe-hint"])
                table = gr.Dataframe(label="الكشف كما قرأه النظام (بالسلسلة الرصيدية)", show_label=False,
                                     interactive=False, elem_classes=["ledger-table"], max_height=560, wrap=True,
                                     column_widths=render_column_widths(ROW_COLUMNS))
                with gr.Accordion("صفحات الكشف (معاينة بصرية)", open=False):
                    gallery = gr.Gallery(columns=5, show_label=False, height="auto")
            with gr.Column(scale=4, min_width=340, elem_classes=["pane", "pane-chat"]):
                gr.Markdown("### اسأل عن كشفك", rtl=True, elem_classes=["pane-title"])
                chat = gr.Chatbot(
                    show_label=False, rtl=True, height=440, elem_id="chat-surface",
                    placeholder="اسأل عن أي مبلغ أو مجموع أو عدد أو رصيد — يُحسب بالأدوات ثم يُصاغ لك.",
                    examples=[{"text": t} for t in EXAMPLE_QUESTIONS])
                q = gr.Textbox(show_label=False, placeholder="اكتب سؤالك عن الكشف بالعربية…",
                               info="تلميح: لأدقّ نتيجة اذكر نوع الحركة (تحويل صادر/وارد، إيداع، سحب) أو الشهر عند الحاجة.",
                               rtl=True, submit_btn="اسأل")
                with gr.Accordion("الصفوف التي بُني عليها الجواب", open=True, visible=False) as evidence:
                    raw_note = gr.Markdown(visible=False, rtl=True)
                    evidence_list = gr.HTML("", elem_id="evidence-list")
                    raw = gr.Dataframe(interactive=False, elem_id="evidence-table", max_height=280, wrap=True,
                                       visible=False)
                    with gr.Row(equal_height=True):
                        evidence_all = gr.Checkbox(label="اعرض كل ما فحصه", value=False, visible=False,
                                                   scale=2)
                        evidence_show = gr.Button("اعرضها في الكشف", size="sm", scale=1, min_width=120)
                # **قطعُ الاسترجاع مخفيّةٌ عن المستخدم (ملاحظةُ المالك 2026-12-02):** تشخيصٌ للمطوّر لا يفيد
                # مستخدمًا؛ والمكوّنُ باقٍ مخفيًّا لأنّ نقطةَ `/answer` تُعيده (عقدُ المحرّك لا يتغيّر).
                src = gr.Markdown(rtl=True, visible=False)
        # **البند ٢ — زرُّ التنزيل:** الملفُّ يُبنى بالنواة نفسها التي يُبنى بها ملفُّ سطر الأوامر،
        # فالمقابلةُ خليّةً بخليّة في `tests/test_app_excel_button.py` قائمةٌ لا موعودة. **والملفُّ يظهر
        # بعد بنائه وحدَه** — لا خانةَ ملفٍّ فارغةٌ تنتظر (إعادةُ التصميم).
        with gr.Row(elem_classes=["downloads"]):
            xlsx_btn = gr.Button("تنزيل الكشف (Excel)", size="sm")
            conv_btn = gr.Button("تنزيل المحادثة (سؤال · جواب · أدلّة)", size="sm")
        xlsx_note = gr.Markdown(rtl=True)
        xlsx_file = gr.File(label="ملفّ الكشف (xlsx)", visible=False, height=90)
        conv_note = gr.Markdown(rtl=True)
        conv_file = gr.File(label="ملفّ المحادثة (Excel)", visible=False, height=90)
    with gr.Accordion("عن المشروع", open=False, elem_classes=["about"]):
        gr.Markdown(ABOUT, rtl=True)

    _filter_inputs = [filter_col, filter_value, filter_from, filter_to]
    # **نقطةُ فلترةٍ واحدة (عقدُ المحرّك):** `gr.on` (مكوّنُ Gradio) يربط محفّزاتِ الخانات كلَّها بنقطةٍ
    # واحدة، و`always_last` سلوكُ `.change` القائم: آخرُ قيمةٍ كُتبت تُطبَّق دائمًا. ومنتقي التاريخ
    # لا حدثَ `input` له في هذا الإصدار (مقيس) ⇒ `change` وحدَه.
    _filter_triggers = [filter_col.input, filter_col.change, filter_value.input, filter_value.change,
                        filter_from.submit, filter_from.blur, filter_to.submit, filter_to.blur]
    gr.on(_filter_triggers, filter_rows,
          inputs=_filter_inputs + [sess_state], outputs=table, trigger_mode="always_last",
          api_name="filter_rows",
          api_description="يفلتر جدولَ كشف الجلسة: عمودٌ وقيمة، ومدى تاريخٍ بصيغة YYYY-MM-DD. "
                          "والقيمُ الفارغة تُعيد الجدولَ كلَّه.")
    filter_clear.click(lambda s: ("كل الأعمدة", "", None, "", "", filter_rows("", sess=s), _table_badge()),
                       inputs=[sess_state],
                       outputs=[filter_col, filter_value, filter_month, filter_from, filter_to, table,
                                table_badge],
                       api_visibility="private")
    # أيُّ فلترةٍ يكتبها المستخدمُ تُنهي العرضَ المقصور ⇒ تُطفأ الشارة.
    gr.on(_filter_triggers, _table_badge, outputs=table_badge, api_visibility="private")
    # **الشهرُ يملأ المدى** (فيُطبَّق الفلترُ بحدث `change` ثمّ يُطبَّق الفلتر — ولا نقطةَ عقدٍ جديدة.
    filter_month.input(month_range, inputs=filter_month, outputs=[filter_from, filter_to],
                       api_visibility="private"
                       ).then(filter_rows, inputs=_filter_inputs + [sess_state], outputs=table,
                              api_visibility="private"
                              ).then(_table_badge, outputs=table_badge, api_visibility="private")
    # **«اعرضها في الكشف»** (القائمةُ والأدلّة): الجدولُ يعرض تلك الصفوفَ وحدَها، و«عرض الكل» يُعيده.
    look_btn.click(show_suspects_in_table, inputs=[sess_state], outputs=[table, table_badge],
                   api_visibility="private")
    evidence_show.click(show_evidence_in_table, inputs=[evidence_all, sess_state], outputs=[table, table_badge],
                        api_visibility="private")
    # **اللوحةُ المرئيّة تُبنى على الخادم من حالة الجلسة** (مراجعةُ Gemini 2026-12-03): لا جدولَ يذهب إلى
    # المتصفّح ويعود ليُصنع منه سطرُ HTML. وخانةُ «كل ما فحصه» تبدّل القائمةَ وملاحظتَها وحدهما.
    evidence_all.input(evidence_panel, inputs=[evidence_all, sess_state],
                       outputs=[evidence_list, raw_note, evidence_all, evidence], api_visibility="private")
    again_btn.click(lambda: (gr.update(visible=True), gr.update(visible=False)),
                    outputs=[start_area, again_btn], api_visibility="private")
    pdf_in.change(lambda f: gr.update(interactive=bool(f)),
                  inputs=pdf_in, outputs=btn, api_visibility="private")
    delete_ack.change(lambda v: gr.update(interactive=bool(v)),
                      inputs=delete_ack, outputs=delete_btn, api_visibility="private")
    xlsx_btn.click(export_xlsx, inputs=[sess_state], outputs=[xlsx_file, xlsx_note],
                   api_name="export_xlsx", api_description="ملفُّ Excel لكشف الجلسة."
                   ).then(lambda f: gr.update(visible=bool(f)), inputs=xlsx_file, outputs=xlsx_file,
                          api_visibility="private")
    # **البند ١٠ — تنزيلُ المحادثة:** سؤالٌ وجوابٌ وأدلّةٌ من القاعدة (تبقى بعد الإغلاق).
    conv_btn.click(_conversation_export, inputs=[sess_state], outputs=[conv_file, conv_note],
                   api_name="download_conversation",
                   api_description="ملفُّ محادثة الجلسة (سؤال · جواب · أدلّة) من دفترها."
                   ).then(lambda f: gr.update(visible=bool(f)), inputs=conv_file, outputs=conv_file,
                          api_visibility="private")
    # **السؤالُ نقطتان في العقد**: `/add_question` يضعه في المحادثة فورًا، ثمّ `/answer` يجيب عنه.
    # والإرسالُ زرُّ خانة السؤال نفسِها (`submit_btn`) — حدثُ `submit` واحدٌ للضغطة وزرّ الإدخال.
    q.submit(prepare_ask, inputs=[q, chat, sess_state], outputs=[chat, q, sess_state],
             show_progress="hidden", api_name="add_question",
             api_description="الخطوةُ الأولى من السؤال: يضعه في المحادثة ويحفظه للجلسة — "
                             "ثمّ نادِ /answer."
             ).then(ask_followup, inputs=[chat, key_in, sess_state],
                    outputs=[chat, src, raw, raw_note],
                    show_progress_on=[chat], api_name="answer",
                    api_description="الخطوةُ الثانية: يجيب عن السؤال المحفوظ بمفتاح OpenRouter "
                                    "الخاصّ بالزائر، ويُعيد المحادثةَ وكلَّ الصفوف التي فحصها الوكيل، "
                                    "وعمودُ «بُني عليه الجواب» يعلّم ما بُني عليه الجواب منها."
                    ).then(lambda s: evidence_panel(False, s), inputs=[sess_state],
                           outputs=[evidence_list, raw_note, evidence_all, evidence], api_visibility="private")
    chat.example_select(_example_question, outputs=q, api_visibility="private")
    # **R93-2 · حدثٌ ثانٍ على زرّ القراءة:** يمسح أسطحَ السؤال الأربعة — مستقلٌّ عن مسار القراءة
    # فلا يقف في طريقه ولا يُنتظره.
    btn.click(_reset_qa_surfaces, inputs=[sess_state], outputs=[chat, src, raw, raw_note],
              show_progress="hidden", api_visibility="private"
              ).then(lambda: gr.update(visible=False), outputs=evidence, api_visibility="private")
    # **ومخرجاتُ كشفٍ محمَّل** — قائمةٌ واحدة لزرّ القراءة و«جرّب الآن» (يُعيدان الصيغةَ نفسَها).
    statement_outputs = [ticker, table, kpi, gallery, filter_col, filter_value,
                         filter_from, filter_to, intake_note, sess_state]
    btn.click(process_pdf, inputs=[pdf_in, skip_rejected_in, key_in, sess_state],
              outputs=statement_outputs, show_progress_on=[ticker], api_name="process_pdf",
              api_description="يقرأ كشفَ PDF بمفتاح OpenRouter الخاصّ بالزائر (يُرفض بلا مفتاحٍ "
                              "على السطح العامّ) ويبني دفترَ الجلسة."
              ).then(_loaded_view, inputs=[sess_state], outputs=[loaded, filter_month], api_visibility="private"
              ).then(_start_view, inputs=[sess_state], outputs=[start_area, again_btn], api_visibility="private"
              ).then(_look_view, inputs=[sess_state], outputs=[look, look_card], api_visibility="private")
    # **«جرّب الآن»:** ومعه مسحُ أسطح السؤال (كشفٌ آخر ⇒ لا سؤالَ من القديم).
    try_btn.click(try_now, inputs=[sess_state], outputs=statement_outputs,
                  show_progress_on=[ticker], api_name="try_now",
                  api_description="«جرّب الآن»: الكشفُ الاصطناعيّ وقراءتُه المسجَّلة في جلستك، "
                                  "بلا مفتاحٍ وبلا كلفة (السطحُ العامّ وحده)."
                  ).then(_loaded_view, inputs=[sess_state], outputs=[loaded, filter_month], api_visibility="private"
                  ).then(_start_view, inputs=[sess_state], outputs=[start_area, again_btn], api_visibility="private"
                  ).then(_look_view, inputs=[sess_state], outputs=[look, look_card], api_visibility="private")
    try_btn.click(_reset_qa_surfaces, inputs=[sess_state], outputs=[chat, src, raw, raw_note],
                  show_progress="hidden", api_visibility="private"
                  ).then(lambda: gr.update(visible=False), outputs=evidence, api_visibility="private")
    delete_btn.click(_delete_statement_click, inputs=[sess_state], outputs=[
        delete_note, ticker, table, kpi, gallery, chat, src, raw, raw_note],
        api_name="delete_statement",
        api_description="يحذف دفترَ هذه الجلسة ومحادثتَها وملفّاتها."
        ).then(_loaded_view, inputs=[sess_state], outputs=[loaded, filter_month], api_visibility="private"
        ).then(_start_view, inputs=[sess_state], outputs=[start_area, again_btn], api_visibility="private"
        ).then(_look_view, inputs=[sess_state], outputs=[look, look_card], api_visibility="private"
        ).then(lambda: (gr.update(visible=False), False), outputs=[privacy_panel, delete_ack],
               api_visibility="private")
    demo.load(_start_session, outputs=[sess_state], api_visibility="private")

#: **نصوصُ Gradio الإنجليزيةُ بالعربية (ملاحظةُ المالك 2026-12-02):** «Drop File Here · or · Click to Upload»
#: كانت تظهر في خانة الرفع لمتصفّحٍ لغتُه الإنجليزية. مفاتيحُها مفاتيحُ المكتبة نفسِها (`upload_text.*`).
_UPLOAD_AR = {"upload_text.drop_file": "اسحب ملفّ الكشف إلى هنا",
              "common.or": "أو",
              "upload_text.click_to_upload": "اضغط لاختيار الملف"}
UI_I18N = gr.I18n(en=_UPLOAD_AR, ar=_UPLOAD_AR)

if __name__ == "__main__":
    # **البصمةُ تُكتب هنا وحدَه (R78-1):** هذا الموضعُ هو الذي تصير فيه هذه العمليةُ *هي التي تُجيب*
    # على المنفذ — فتصدق البصمةُ على الكود الذي يُنتج الأرقامَ فعلًا، لا على كودٍ استورَد الملفَّ للحظة.
    APP_CODE_STAMP = _write_code_stamp()
    # **إيقافُ الخادم خروجٌ عاديّ (الشرط ١ · 2026-10-30):** `SIGTERM` (ما يرسله مضيفٌ يُعيد التشغيل) كان
    # يُنهي العمليّةَ بلا خروج ⇒ مجلّداتُ الجلسات المفتوحة (`TemporaryDirectory`) تبقى بدفاترها. فتُوجَّه إلى
    # معالج Ctrl-C في المكتبة القياسيّة (`signal.default_int_handler`)، وGradio تُغلق خادمَها عليه
    # (`Blocks.block_thread`)، ثمّ يمحو بايثون عند الخروج كلَّ مجلّدٍ مؤقّتٍ ما زال حيًّا. **وحدُّه:**
    # القتلُ القسريّ (`SIGKILL`) لا يُلتقط. يحرسه `test_condition_1_stopping_the_server_leaves_no_session_folder`.
    import signal

    signal.signal(signal.SIGTERM, signal.default_int_handler)
    # **لا سجلَّ تشغيلاتٍ في متصفّح الزائر (الشرطان ١ و٤ · 2026-10-30):** Gradio 6 تحفظ افتراضًا مدخلاتِ كلّ نقطةٍ
    # عامّة ومخرجاتِها في `localStorage` المتصفّح (`run_history`). قِيس في متصفّحٍ على هذا التطبيق: ما كُتب في خانة
    # المفتاح محفوظٌ في مدخلات `/answer`، وجدولُ الكشف في مخرجات «جرّب الآن»، ويبقيان بعد إغلاق الصفحة. ومفتاحُ
    # المكتبة نفسُها يُطفئه ويمحو ما حفظه هذا التطبيقُ في المتصفّح. يحرسه `test_condition_4_no_run_history_is_kept`.
    demo.launch(theme=THEME, css=RTL_CSS, head=HEAD, js=IFRAME_RESIZE_JS, run_history=False, i18n=UI_I18N)
