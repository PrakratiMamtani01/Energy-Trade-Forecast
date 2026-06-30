import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
        raise RuntimeError("Model API key is not set")
# ----------------------------------------------------------------------------
# Metrics contract
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class BlockMetrics:
    """One delivery block ('base' or 'peak') for a single delivery period.

    forward_price / dislocation are optional: level-only periods (view ==
    'level only (no forward)') carry no forward, so the note discusses the
    level and its drivers without stating a long/short.
    """

    name: str                              # "base" | "peak"
    mean_pred: float                       # forecast block mean, EUR/MWh
    fair_value: float                      # bias-corrected fair value, EUR/MWh
    direction: str                         # the 'view' string (free text)
    dislocation: Optional[float] = None    # fair_value - forward, EUR/MWh (if any)
    forward_price: Optional[float] = None  # EEX/EPEX forward, EUR/MWh (if any)
    drivers: Dict[str, float] = field(default_factory=dict)  # this block's driver means


@dataclass(frozen=True)
class DayCommentaryInput:
    date: str                       # "2026-03-30"
    period_label: str               # e.g. "W block, start 2026-03-30"
    base: BlockMetrics
    peak: BlockMetrics
    skill: Dict[str, float] = field(default_factory=dict)  # optional global context


# ----------------------------------------------------------------------------
# Allowed-value gathering + number extraction
# ----------------------------------------------------------------------------

_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
# date (YYYY-MM-DD) and clock (HH:MM) tokens must be removed before number
# extraction, else their separators are misread as signs (e.g. -04, -15).
_DATETIME_RE = re.compile(r"\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}")


def _round_key(x: float) -> float:
    return round(float(x), 4)


def gather_allowed(day: DayCommentaryInput, extra: Sequence[float] = ()) -> List[float]:
    """Every numeric value the note may legitimately contain."""
    vals: List[float] = []
    for b in (day.base, day.peak):
        vals += [b.mean_pred, b.fair_value]
        if b.dislocation is not None:
            vals.append(b.dislocation)
        if b.forward_price is not None:
            vals.append(b.forward_price)
        vals += list(b.drivers.values())
    vals += list(day.skill.values())
    m = re.match(r"(\d{4})", day.date)  # delivery year, so a date reference is grounded
    if m:
        vals.append(float(m.group(1)))
    vals += [float(e) for e in extra]
    return [float(v) for v in vals]


def extract_numbers(text: str) -> List[float]:
    """Pull every number out of free text. Handles signs, thousands commas, %.

    ISO dates and clock times are masked first so their separators are not
    misread as signs.
    """
    text = _DATETIME_RE.sub(" ", text)
    out: List[float] = []
    for tok in _NUM_RE.findall(text):
        try:
            out.append(float(tok.replace(",", "")))
        except ValueError:
            continue
    return out


# ----------------------------------------------------------------------------
# Grounding validator
# ----------------------------------------------------------------------------


@dataclass
class GroundingResult:
    ok: bool
    extracted: List[float]
    ungrounded: List[float]


def ground_check(
    text: str,
    allowed: Sequence[float],
    *,
    abs_tol: float = 0.5,
    rel_tol: float = 0.02,
) -> GroundingResult:
    """A number is grounded if within tolerance of *some* allowed value.

    Tolerance absorbs rounding (52.30 -> "52"). Permissive on matching, strict
    on emission: the model is told not to compute, so any number it prints
    should already be one we supplied.
    """
    allowed_list = sorted({_round_key(a) for a in allowed})
    extracted = extract_numbers(text)
    ungrounded = [
        v for v in extracted
        if not any(abs(v - a) <= max(abs_tol, rel_tol * abs(a)) for a in allowed_list)
    ]
    return GroundingResult(ok=not ungrounded, extracted=extracted, ungrounded=ungrounded)


# ----------------------------------------------------------------------------
# Prompt rendering
# ----------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are an analyst on a European power trading desk writing a terse "
    "morning driver note for the day-ahead-to-curve view (French zone).\n"
    "STRICT RULES:\n"
    "1. Use ONLY the numbers provided below. Do not compute, estimate, average, "
    "or infer any new number.\n"
    "2. Keep every unit exactly as given (MW stays MW, EUR/MWh stays EUR/MWh). "
    "Never convert units.\n"
    "3. Refer to the single delivery period given. Do not write year ranges.\n"
    "4. 4-6 sentences. Explain WHY the view points the way it does, tying it to "
    "the block's drivers (residual load, solar, wind, load) and, when a forward "
    "price is given, to where fair value sits relative to it.\n"
    "5. If a block has NO forward price, comment on the price level and its "
    "drivers only; do not state a long/short position for that block.\n"
    "6. Plain prose, no bullet points, no headers."
)

_HUMAN_TEMPLATE = """Delivery: {date}  ({period_label})

BASE block:
{base}

PEAK block:
{peak}

Model skill context:
{skill}

Write the note now."""


def _render_block(b: BlockMetrics) -> str:
    lines = [
        f"  mean_pred    = {b.mean_pred:.2f} EUR/MWh",
        f"  fair_value   = {b.fair_value:.2f} EUR/MWh",
    ]
    if b.forward_price is not None:
        lines.append(f"  forward_price = {b.forward_price:.2f} EUR/MWh")
    if b.dislocation is not None:
        lines.append(f"  dislocation  = {b.dislocation:+.2f} EUR/MWh")
    lines.append(f"  view         = {b.direction}")
    if b.drivers:
        lines.append("  drivers (this block's mean):")
        for k, v in b.drivers.items():
            lines.append(f"    {k} = {v:g}")
    return "\n".join(lines)


def _fmt_kv(d: Dict[str, float]) -> str:
    if not d:
        return "  (none)"
    return "\n".join(f"  {k} = {v:g}" for k, v in d.items())


def render_human(day: DayCommentaryInput) -> str:
    return _HUMAN_TEMPLATE.format(
        date=day.date,
        period_label=day.period_label,
        base=_render_block(day.base),
        peak=_render_block(day.peak),
        skill=_fmt_kv(day.skill),
    )


def deterministic_fallback(day: DayCommentaryInput) -> str:
    """Guaranteed-grounded note built mechanically from the dict."""

    def seg(b: BlockMetrics) -> str:
        s = f"{b.name} fair value {b.fair_value:.2f} EUR/MWh (mean_pred {b.mean_pred:.2f}"
        if b.forward_price is not None:
            s += f", forward {b.forward_price:.2f}"
        if b.dislocation is not None:
            s += f", dislocation {b.dislocation:+.2f}"
        s += f"); view: {b.direction}"
        return s

    return f"On {day.date} ({day.period_label}), {seg(day.base)}. {seg(day.peak)}."


# ----------------------------------------------------------------------------
# LangChain / Gemini chain
# ----------------------------------------------------------------------------

def build_chain(model: str, temperature: float = 0.0):
    llm = ChatGoogleGenerativeAI(
        model=model, temperature=temperature,
        google_api_key=os.getenv("GEMINI_API_KEY"),
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{human}"),
        MessagesPlaceholder("correction"),     # zero or more messages
    ])
    return prompt | llm | StrOutputParser(), model



# ----------------------------------------------------------------------------
# Single-period generation: validate -> retry -> reject+fallback
# ----------------------------------------------------------------------------


@dataclass
class Commentary:
    date: str
    text: str
    grounded: bool
    rejected: bool          # True if LLM output was discarded for the fallback
    attempts: int
    extracted: List[float]
    ungrounded: List[float]
    raw: str                # last raw LLM output (for logging)
    error: Optional[str] = None


def generate_commentary(
    day: DayCommentaryInput,
    chain,
    *,
    allowed_extra: Sequence[float] = (),
    abs_tol: float = 0.5,
    rel_tol: float = 0.02,
) -> Commentary:
    allowed = gather_allowed(day, extra=allowed_extra)
    human = render_human(day)

    def _invoke(correction_msgs):
        return chain.invoke({"human": human, "correction": correction_msgs})

    raw = ""
    try:
        raw = _invoke([]) 
        res = ground_check(raw, allowed, abs_tol=abs_tol, rel_tol=rel_tol)
        if res.ok:
            return Commentary(day.date, raw.strip(), True, False, 1, res.extracted, [], raw)

        bad = ", ".join(f"{u:g}" for u in res.ungrounded)
        correction = (
            f"Your previous note contained numbers that were NOT in the provided "
            f"data: {bad}. Rewrite using only the supplied values; remove or "
            f"rephrase anything that introduced those numbers."
        )
        raw = _invoke([HumanMessage(content=correction)])
        res = ground_check(raw, allowed, abs_tol=abs_tol, rel_tol=rel_tol)
        if res.ok:
            return Commentary(day.date, raw.strip(), True, False, 2, res.extracted, [], raw)

        fb = deterministic_fallback(day)
        fb_res = ground_check(fb, allowed, abs_tol=abs_tol, rel_tol=rel_tol)
        return Commentary(day.date, fb, fb_res.ok, True, 2, res.extracted, res.ungrounded, raw)
    except Exception as e:  # API / network / parse failure mode
        fb = deterministic_fallback(day)
        return Commentary(day.date, fb, True, True, 0, [], [], raw, error=f"{type(e).__name__}: {e}")