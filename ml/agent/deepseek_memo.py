"""Grounded DeepSeek research memo agent with offline deterministic fallback.

The DeepSeek API key is read only from the ``DEEPSEEK_API_KEY`` environment
variable and is never logged, printed, or included in returned artifacts.
Without a key (or with ``--dry-run``) the agent returns a deterministic memo
built exclusively from local evidence keys, with ``fallback_used=True``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.schemas.agent_memo import (
    INSUFFICIENT_EVIDENCE,
    AgentMemo,
    MemoClaim,
    MemoRequest,
    OK_STATUS,
)


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ABLATION_PATH = (
    PROJECT_ROOT / "ml" / "data" / "models" / "lgbm_v1" / "ablation_metrics.json"
)
DEFAULT_MODEL_CARD_PATH = (
    PROJECT_ROOT / "ml" / "data" / "sentiment" / "hf_model_card.json"
)
DEFAULT_AUDIT_PATH = (
    PROJECT_ROOT / "docs" / "audits" / "g4_master_active_diff.json"
)

API_KEY_ENV = "DEEPSEEK_API_KEY"
DEEPSEEK_API_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = "deepseek-chat"
DEFAULT_QUESTION = "Ringkas temuan riset utama dan batasannya."

CORE_EVIDENCE_KEYS: Tuple[str, ...] = (
    "model_b_lightgbm.all_active.cagr",
    "model_b_lightgbm.liquid_subuniverse.cagr",
    "mdhugol.mean_p_neutral",
)

SYSTEM_PROMPT = """\
Kamu adalah FinSentiMind Research Memo Agent yang hanya boleh memakai EVIDENCE.

ATURAN WAJIB:
1. Balas HANYA JSON valid berbentuk:
   {"status": "OK" | "INSUFFICIENT_EVIDENCE", "claims": [{"text": "...", "cited_keys": ["..."]}], "caveats": ["..."]}
2. Setiap claim wajib mengutip minimally satu key yang ada PERSIS di EVIDENCE lewat "cited_keys".
   Jangan pernah menyebut key, angka, ticker, atau tanggal yang tidak ada di EVIDENCE.
3. DILARANG membuat target harga nominal ("price target", "target harga", "TP Rp ..."), rekomendasi beli/jual, atau janji return.
4. Jika EVIDENCE tidak cukup untuk menjawab pertanyaan, balas:
   {"status": "INSUFFICIENT_EVIDENCE", "claims": [], "caveats": ["..."]}.
5. Bila key tersedia, WAJIB menyebut caveat liquid_subuniverse: Model B LightGBM CAGR 0.0006 vs all_active 1.6422
   (slice point-in-time; performa all_active tidak boleh digeneralisasi).
6. Bila key tersedia, WAJIB menyebut caveat mdhugol neutral compression: mean_p_neutral=0.9504
   dan bahwa s_hf_damped dipakai untuk mengurangi kompresi netral.
7. Semua output adalah riset edukatif read-only, bukan nasihat investasi dan bukan sinyal eksekusi.
"""


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        if not path.is_file():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, ValueError):
        return None


def _put_number(evidence: Dict[str, Any], key: str, value: Any) -> None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        evidence[key] = value


def _put_text(evidence: Dict[str, Any], key: str, value: Any) -> None:
    if isinstance(value, str) and value.strip():
        evidence[key] = value


def build_grounded_evidence(
    ablation_path: Optional[Path | str] = None,
    model_card_path: Optional[Path | str] = None,
    audit_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Build the evidence map from local JSON artifacts; missing files are skipped."""
    ablation = _load_json(Path(ablation_path or DEFAULT_ABLATION_PATH))
    model_card = _load_json(Path(model_card_path or DEFAULT_MODEL_CARD_PATH))
    audit = _load_json(Path(audit_path or DEFAULT_AUDIT_PATH))

    evidence: Dict[str, Any] = {}

    if ablation:
        config = ablation.get("config") or {}
        _put_number(evidence, "config.n_folds", config.get("n_folds"))
        _put_number(evidence, "config.rf_trees", config.get("rf_trees"))
        _put_number(evidence, "config.lgbm_estimators", config.get("lgbm_estimators"))
        _put_number(evidence, "config.seed", config.get("seed"))
        _put_text(evidence, "config.freeze_cutoff", config.get("freeze_cutoff"))

        data_info = ablation.get("data_info") or {}
        _put_number(evidence, "data.rows", data_info.get("rows"))
        _put_number(evidence, "data.tickers", data_info.get("tickers"))
        _put_number(evidence, "data.sessions", data_info.get("sessions"))
        _put_number(
            evidence, "data.zero_volume_rows", data_info.get("zero_volume_rows")
        )

        pink = ablation.get("pink_sheet_gate") or {}
        _put_number(
            evidence,
            "pink_sheet_gate.months_stale_vs_cutoff",
            pink.get("months_stale_vs_cutoff"),
        )
        _put_number(
            evidence, "pink_sheet_gate.gate_months", pink.get("gate_months")
        )
        dropped = pink.get("dropped_features")
        if isinstance(dropped, list) and all(isinstance(item, str) for item in dropped):
            evidence["pink_sheet_gate.dropped_features"] = list(dropped)
        _put_number(
            evidence,
            "pink_sheet_gate.model_a_n_features",
            pink.get("model_a_n_features"),
        )
        _put_number(
            evidence,
            "pink_sheet_gate.model_b_n_features",
            pink.get("model_b_n_features"),
        )

        slices = ablation.get("slices") or {}
        for slice_name in ("all_active", "liquid_subuniverse"):
            _put_text(evidence, f"slice.{slice_name}.policy", slices.get(slice_name))

        for result in ablation.get("results") or []:
            if not isinstance(result, dict) or result.get("combo") != "B_LightGBM":
                continue
            for slice_name in ("all_active", "liquid_subuniverse"):
                slice_data = (result.get("slices") or {}).get(slice_name) or {}
                prefix = f"model_b_lightgbm.{slice_name}"
                _put_number(
                    evidence,
                    f"{prefix}.rows",
                    (slice_data.get("pooled_classification") or {}).get("rows"),
                )
                _put_number(
                    evidence,
                    f"{prefix}.cagr",
                    (slice_data.get("portfolio") or {}).get("cagr"),
                )
                _put_number(
                    evidence,
                    f"{prefix}.sharpe",
                    (slice_data.get("portfolio") or {}).get("sharpe"),
                )
                _put_number(
                    evidence,
                    f"{prefix}.rank_ic_mean",
                    (slice_data.get("pooled_classification") or {}).get(
                        "rank_ic_mean"
                    ),
                )
            break

        families = (ablation.get("shap_family_summary") or {}).get("families") or {}
        for family_name, family_data in families.items():
            if isinstance(family_data, dict):
                _put_number(
                    evidence,
                    f"shap.family_share.{family_name}",
                    family_data.get("share"),
                )

    if model_card:
        model_id = str(model_card.get("model_id") or "")
        if "mdhugol" in model_id.lower():
            _put_number(
                evidence, "mdhugol.mean_p_neutral", model_card.get("mean_p_neutral")
            )
            _put_number(
                evidence, "mdhugol.median_s_hf", model_card.get("median_s_hf")
            )
            _put_number(
                evidence,
                "mdhugol.articles_scored",
                model_card.get("articles_scored"),
            )
            _put_number(
                evidence,
                "mdhugol.mapped_articles",
                model_card.get("mapped_articles"),
            )
            _put_number(
                evidence,
                "mdhugol.session_mapped_articles",
                model_card.get("session_mapped_articles"),
            )
            _put_number(
                evidence,
                "mdhugol.damping_floor",
                model_card.get("damping_floor"),
            )
            formulas = model_card.get("formulas") or {}
            _put_text(
                evidence,
                "mdhugol.s_hf_damped_formula",
                formulas.get("s_hf_damped"),
            )

    if audit:
        _put_number(evidence, "audit.master_count", audit.get("master_count"))
        _put_number(evidence, "audit.active_count", audit.get("active_count"))
        _put_number(
            evidence, "audit.master_only_count", audit.get("master_only_count")
        )
        zero_volume = audit.get("zero_volume") or {}
        _put_number(
            evidence, "audit.zero_volume_rows", zero_volume.get("zero")
        )
        _put_number(
            evidence, "audit.zero_volume_pct", zero_volume.get("pct")
        )
        sma_null = audit.get("sma200_null") or {}
        _put_number(
            evidence, "audit.sma200_null_rows", sma_null.get("null")
        )
        _put_number(
            evidence, "audit.sma200_null_pct", sma_null.get("pct")
        )

    return evidence


def has_core_evidence(evidence: Dict[str, Any]) -> bool:
    """Return True only when the required grounding keys are present and numeric."""
    for key in CORE_EVIDENCE_KEYS:
        value = evidence.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return False
    return True


def _liquid_caveat(evidence: Dict[str, Any]) -> str:
    liquid = evidence.get("model_b_lightgbm.liquid_subuniverse.cagr")
    active = evidence.get("model_b_lightgbm.all_active.cagr")
    liquid_sharpe = evidence.get("model_b_lightgbm.liquid_subuniverse.sharpe")
    active_sharpe = evidence.get("model_b_lightgbm.all_active.sharpe")
    text = (
        "Caveat liquid_subuniverse: Model B LightGBM CAGR "
        f"{liquid:.4f} vs all_active {active:.4f}"
    )
    if isinstance(liquid_sharpe, (int, float)) and isinstance(
        active_sharpe, (int, float)
    ):
        text += f" (Sharpe {liquid_sharpe:.4f} vs {active_sharpe:.4f})"
    text += (
        "; slice point-in-time memakai close_t >= 100 IDR dan median traded "
        "value 20 sesi >= 500.000.000 IDR, sehingga performa all_active tidak "
        "boleh digeneralisasi."
    )
    return text


def _mdhugol_caveat(evidence: Dict[str, Any]) -> str:
    mean_neutral = evidence.get("mdhugol.mean_p_neutral")
    median_s_hf = evidence.get("mdhugol.median_s_hf")
    text = f"Caveat mdhugol neutral compression: mean_p_neutral={mean_neutral:.4f}"
    if isinstance(median_s_hf, (int, float)):
        text += f" (median_s_hf={median_s_hf:.6f})"
    text += (
        "; mayoritas headline dinilai netral sehingga s_hf mentah dekat nol. "
        "Gunakan s_hf_damped=(p_pos-p_neg)/(1-p_neu+0.05) untuk mengurangi "
        "kompresi netral."
    )
    return text


def _has_liquid_pair(evidence: Dict[str, Any]) -> bool:
    return all(
        isinstance(evidence.get(key), (int, float))
        and not isinstance(evidence.get(key), bool)
        for key in (
            "model_b_lightgbm.liquid_subuniverse.cagr",
            "model_b_lightgbm.all_active.cagr",
        )
    )


def required_caveats(evidence: Dict[str, Any]) -> List[str]:
    caveats: List[str] = []
    if _has_liquid_pair(evidence):
        caveats.append(_liquid_caveat(evidence))
    if isinstance(evidence.get("mdhugol.mean_p_neutral"), (int, float)):
        caveats.append(_mdhugol_caveat(evidence))
    caveats.append(
        "Riset edukatif read-only; bukan nasihat investasi, tanpa target harga "
        "nominal, dan tanpa live trading."
    )
    return caveats


def _ensure_required_caveats(
    caveats: List[str], evidence: Dict[str, Any], status: str
) -> List[str]:
    merged = list(caveats)
    if status != OK_STATUS:
        return merged
    lowered = " ".join(merged).lower()
    if _has_liquid_pair(evidence) and "liquid_subuniverse" not in lowered:
        merged.append(_liquid_caveat(evidence))
    if (
        isinstance(evidence.get("mdhugol.mean_p_neutral"), (int, float))
        and "mean_p_neutral" not in lowered
    ):
        merged.append(_mdhugol_caveat(evidence))
    return merged


def _insufficient_memo(
    evidence: Dict[str, Any],
    request: MemoRequest,
    *,
    fallback_used: bool,
) -> AgentMemo:
    missing = [key for key in CORE_EVIDENCE_KEYS if key not in evidence]
    caveats = [
        "INSUFFICIENT_EVIDENCE: artefak grounding inti tidak lengkap atau data "
        "yang diminta tidak tersedia; tidak ada klaim yang dibuat."
    ]
    if missing:
        caveats.append(f"Key bukti inti yang hilang: {', '.join(missing)}.")
    if request.ticker:
        caveats.append(
            f"Ticker {request.ticker} disebut sebagai konteks; tidak ada bukti "
            "ticker-spesifik dalam artefak grounding."
        )
    caveats.append(
        "Riset edukatif read-only; bukan nasihat investasi, tanpa target harga "
        "nominal, dan tanpa live trading."
    )
    return AgentMemo(
        status=INSUFFICIENT_EVIDENCE,
        no_price_target=True,
        fallback_used=fallback_used,
        ticker=request.ticker,
        question=request.question,
        evidence=evidence,
        claims=[],
        caveats=caveats,
    )


def _add_claim(
    claims: List[MemoClaim],
    evidence: Dict[str, Any],
    text: str,
    cited_keys: List[str],
) -> None:
    if all(key in evidence for key in cited_keys):
        claims.append(MemoClaim(text=text, cited_keys=cited_keys))


def build_deterministic_memo(
    evidence: Dict[str, Any], request: MemoRequest
) -> AgentMemo:
    """Build an offline memo citing only keys present in ``evidence``."""
    if not has_core_evidence(evidence):
        return _insufficient_memo(evidence, request, fallback_used=True)

    claims: List[MemoClaim] = []

    liquid_cagr = evidence["model_b_lightgbm.liquid_subuniverse.cagr"]
    active_cagr = evidence["model_b_lightgbm.all_active.cagr"]
    liquid_sharpe = evidence.get("model_b_lightgbm.liquid_subuniverse.sharpe")
    active_sharpe = evidence.get("model_b_lightgbm.all_active.sharpe")
    liquid_keys = [
        "model_b_lightgbm.liquid_subuniverse.cagr",
        "model_b_lightgbm.all_active.cagr",
        "model_b_lightgbm.liquid_subuniverse.sharpe",
        "model_b_lightgbm.all_active.sharpe",
    ]
    liquid_text = (
        "Model B LightGBM: all_active CAGR "
        f"{active_cagr:.4f}"
    )
    if isinstance(active_sharpe, (int, float)):
        liquid_text += f"/Sharpe {active_sharpe:.4f}"
    liquid_text += f" vs liquid_subuniverse CAGR {liquid_cagr:.4f}"
    if isinstance(liquid_sharpe, (int, float)):
        liquid_text += f"/Sharpe {liquid_sharpe:.4f}"
    liquid_text += (
        "; performa all_active tidak terkonfirmasi pada slice likuid "
        "point-in-time."
    )
    _add_claim(claims, evidence, liquid_text, liquid_keys)

    mean_neutral = evidence["mdhugol.mean_p_neutral"]
    median_s_hf = evidence.get("mdhugol.median_s_hf")
    mdhugol_keys = ["mdhugol.mean_p_neutral", "mdhugol.median_s_hf"]
    mdhugol_text = f"Skor sentimen mdhugol terkompresi netral: mean_p_neutral={mean_neutral:.4f}"
    if isinstance(median_s_hf, (int, float)):
        mdhugol_text += f" dan median_s_hf={median_s_hf:.6f}"
    mdhugol_text += "; skor s_hf_damped dipakai untuk mengurangi kompresi netral."
    _add_claim(claims, evidence, mdhugol_text, mdhugol_keys)

    dropped = evidence.get("pink_sheet_gate.dropped_features")
    months = evidence.get("pink_sheet_gate.months_stale_vs_cutoff")
    gate = evidence.get("pink_sheet_gate.gate_months")
    if isinstance(dropped, list) and isinstance(months, (int, float)):
        pink_text = (
            f"Gate Pink Sheet membekukan {len(dropped)} fitur makro "
            f"({', '.join(dropped)}) karena months_stale_vs_cutoff={months}"
        )
        if isinstance(gate, (int, float)):
            pink_text += f" melewati ambang {gate} bulan"
        pink_text += "."
        _add_claim(
            claims,
            evidence,
            pink_text,
            [
                "pink_sheet_gate.dropped_features",
                "pink_sheet_gate.months_stale_vs_cutoff",
                "pink_sheet_gate.gate_months",
            ],
        )

    n_folds = evidence.get("config.n_folds")
    rf_trees = evidence.get("config.rf_trees")
    if isinstance(n_folds, (int, float)) and isinstance(rf_trees, (int, float)):
        _add_claim(
            claims,
            evidence,
            "Konfigurasi walk-forward memakai "
            f"{int(n_folds)} fold dan {int(rf_trees)} pohon Random Forest "
            "untuk stabilitas memori environment.",
            ["config.n_folds", "config.rf_trees"],
        )

    technical = evidence.get("shap.family_share.Technical")
    macro = evidence.get("shap.family_share.Macro")
    fundamentals = evidence.get("shap.family_share.Fundamentals_5Pillar")
    if all(isinstance(v, (int, float)) for v in (technical, macro, fundamentals)):
        _add_claim(
            claims,
            evidence,
            "Kontribusi SHAP keluarga fitur: "
            f"Technical {technical:.1%}, Macro {macro:.1%}, "
            f"Fundamentals_5Pillar {fundamentals:.1%}.",
            [
                "shap.family_share.Technical",
                "shap.family_share.Macro",
                "shap.family_share.Fundamentals_5Pillar",
            ],
        )

    null_rows = evidence.get("audit.sma200_null_rows")
    null_pct = evidence.get("audit.sma200_null_pct")
    zero_rows = evidence.get("audit.zero_volume_rows")
    zero_pct = evidence.get("audit.zero_volume_pct")
    if all(
        isinstance(v, (int, float))
        for v in (null_rows, null_pct, zero_rows, zero_pct)
    ):
        _add_claim(
            claims,
            evidence,
            f"Data quality universe: zero volume {zero_rows:,} baris "
            f"({zero_pct:.2f}%) dan sma_200 NULL/missing {null_rows:,} baris "
            f"({null_pct:.2f}%).",
            [
                "audit.zero_volume_rows",
                "audit.zero_volume_pct",
                "audit.sma200_null_rows",
                "audit.sma200_null_pct",
            ],
        )

    caveats = required_caveats(evidence)
    if request.ticker:
        caveats.append(
            f"Ticker {request.ticker} disebut sebagai konteks; bukti grounding "
            "bersifat agregat dan tidak ada klaim ticker-spesifik."
        )

    return AgentMemo(
        status=OK_STATUS,
        no_price_target=True,
        fallback_used=True,
        ticker=request.ticker,
        question=request.question,
        evidence=evidence,
        claims=claims,
        caveats=caveats,
    )


def _strip_json_fence(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _call_deepseek(
    request: MemoRequest,
    evidence: Dict[str, Any],
    api_key: str,
    *,
    http_client: Optional[Any] = None,
    model: str = DEEPSEEK_MODEL,
    endpoint: str = DEEPSEEK_API_URL,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    user_payload = {
        "question": request.question,
        "ticker": request.ticker,
        "evidence": evidence,
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(user_payload, ensure_ascii=False),
            },
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.0,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if http_client is None:
        with httpx.Client(timeout=timeout) as client:
            response = client.post(endpoint, headers=headers, json=payload)
    else:
        response = http_client.post(endpoint, headers=headers, json=payload)
    response.raise_for_status()
    body = response.json()
    content = body["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("DeepSeek response content is not text")
    parsed = json.loads(_strip_json_fence(content))
    if not isinstance(parsed, dict):
        raise ValueError("DeepSeek response is not a JSON object")
    return parsed


def _memo_from_llm(
    raw: Dict[str, Any],
    request: MemoRequest,
    evidence: Dict[str, Any],
) -> AgentMemo:
    status = raw.get("status", OK_STATUS)
    caveats = raw.get("caveats", [])
    if not isinstance(caveats, list) or not all(
        isinstance(item, str) for item in caveats
    ):
        raise ValueError("LLM caveats must be a list of strings")
    memo = AgentMemo(
        status=status,
        no_price_target=True,
        fallback_used=False,
        ticker=request.ticker,
        question=request.question,
        evidence=evidence,
        claims=raw.get("claims", []),
        caveats=caveats,
    )
    merged = _ensure_required_caveats(memo.caveats, evidence, memo.status)
    if merged != memo.caveats:
        memo = memo.model_copy(update={"caveats": merged})
    return memo


def generate_memo(
    request: MemoRequest,
    *,
    evidence: Optional[Dict[str, Any]] = None,
    http_client: Optional[Any] = None,
    model: str = DEEPSEEK_MODEL,
    endpoint: str = DEEPSEEK_API_URL,
    timeout: float = 30.0,
) -> AgentMemo:
    """Generate a grounded memo, falling back offline on missing key or errors."""
    ground = evidence if evidence is not None else build_grounded_evidence()

    if not has_core_evidence(ground):
        return _insufficient_memo(ground, request, fallback_used=True)

    if request.dry_run:
        return build_deterministic_memo(ground, request)

    api_key = os.getenv(API_KEY_ENV)
    if not api_key or not api_key.strip():
        logger.info("DeepSeek API key absent; using offline deterministic memo.")
        return build_deterministic_memo(ground, request)

    try:
        raw = _call_deepseek(
            request,
            ground,
            api_key.strip(),
            http_client=http_client,
            model=model,
            endpoint=endpoint,
            timeout=timeout,
        )
        return _memo_from_llm(raw, request, ground)
    except Exception as exc:  # noqa: BLE001 - fallback must cover any provider fault
        logger.warning(
            "DeepSeek memo failed (%s); using offline deterministic fallback.",
            type(exc).__name__,
        )
        return build_deterministic_memo(ground, request)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a grounded FinSentiMind research memo."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Offline deterministic memo; never calls DeepSeek.",
    )
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--ticker", default=None)
    parser.add_argument("--ablation", type=Path, default=DEFAULT_ABLATION_PATH)
    parser.add_argument("--model-card", type=Path, default=DEFAULT_MODEL_CARD_PATH)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT_PATH)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    request = MemoRequest(
        question=args.question,
        ticker=args.ticker,
        dry_run=args.dry_run,
    )
    evidence = build_grounded_evidence(
        ablation_path=args.ablation,
        model_card_path=args.model_card,
        audit_path=args.audit,
    )
    memo = generate_memo(request, evidence=evidence)
    print(json.dumps(memo.model_dump(mode="json"), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
