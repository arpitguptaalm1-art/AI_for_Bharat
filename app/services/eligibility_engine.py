"""Rule-based Government Scheme Eligibility Engine for SchemeSense.

Evaluates user profiles deterministically against structured scheme criteria:
- AND / OR / optional / exclusion conditions
- Missing-info & manual-verification detection
- 3 statuses: eligible | potentially_eligible | not_eligible
- Stores source_url, last_verified, and verification_status for transparency
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

EligibilityStatus = Literal["eligible", "potentially_eligible", "not_eligible"]


class UserEligibilityProfile(BaseModel):
    full_name: str = Field(..., min_length=1, max_length=120)
    age: int | None = Field(default=None, ge=0, le=120)
    gender: str = Field(default="any")
    state: str = Field(default="All India")
    district: str = Field(default="")
    annual_income: float | None = Field(default=None, ge=0)
    occupation: str = Field(default="")
    employment_status: str = Field(default="")
    is_bpl: bool | None = None
    social_category: str = Field(default="")
    is_farmer: bool | None = None
    owns_agricultural_land: bool | None = None
    is_student: bool | None = None
    is_woman_entrepreneur: bool | None = None
    has_disability_certificate: bool | None = None
    has_aadhaar_bank_link: bool | None = None
    consent_to_save: bool = False


class CriterionResult(BaseModel):
    key: str
    label: str
    mandatory: bool
    outcome: Literal["matched", "unmatched", "missing", "verification_required", "exclusion_triggered"]
    expected: str
    actual: str


class SchemeEligibilityResult(BaseModel):
    scheme_id: str
    scheme_name: str
    department: str
    category: str
    level: str
    status: EligibilityStatus
    relevance_score: int
    matching_criteria: list[CriterionResult]
    unmatched_criteria: list[CriterionResult]
    verification_items: list[CriterionResult]
    benefits: list[str]
    required_documents: list[str]
    official_url: str
    source_url: str
    last_verified: str
    verification_status: str
    disclaimer: str = "This automated assessment does not guarantee government approval."


# Structured official & clearly labelled sample development dataset
ELIGIBILITY_SCHEMES: list[dict[str, Any]] = [
    {
        "scheme_id": "pm-kisan",
        "scheme_name": "PM-KISAN Samman Nidhi",
        "department": "Ministry of Agriculture & Farmers Welfare",
        "category": "Agriculture,Rural & Environment",
        "level": "Central",
        "verification_status": "verified_official_reference",
        "source_url": "https://www.myscheme.gov.in/schemes/pm-kisan",
        "official_url": "https://pmkisan.gov.in/",
        "last_verified": "2026-12-01",
        "benefits": [
            "Rs 6,000 per year in 3 equal installments of Rs 2,000",
            "Direct Benefit Transfer (DBT) straight to Aadhaar-linked bank account",
        ],
        "required_documents": [
            "Aadhaar Card",
            "Land Ownership Records (Khatauni / Khasra)",
            "Bank Account Passbook (Aadhaar-seeded)",
            "Active Mobile Number",
        ],
        "criteria": {
            "min_age": 18,
            "requires_farmer": True,
            "requires_agricultural_land": True,
            "requires_aadhaar_bank_link": True,
            "manual_checks": ["Family must not include institutional landholders or income-tax payers."],
        },
    },
    {
        "scheme_id": "pmfby",
        "scheme_name": "Pradhan Mantri Fasal Bima Yojana (PMFBY)",
        "department": "Ministry of Agriculture & Farmers Welfare",
        "category": "Agriculture,Rural & Environment",
        "level": "Central",
        "verification_status": "verified_official_reference",
        "source_url": "https://www.myscheme.gov.in/schemes/pmfby",
        "official_url": "https://pmfby.gov.in/",
        "last_verified": "2026-12-01",
        "benefits": [
            "Affordable crop insurance (2% Kharif, 1.5% Rabi, 5% commercial crops)",
            "Coverage against natural calamities, pests, and post-harvest losses",
        ],
        "required_documents": [
            "Aadhaar Card",
            "Land Possession Certificate / Tenancy Agreement",
            "Crop Sowing Declaration",
            "Bank Passbook",
        ],
        "criteria": {
            "min_age": 18,
            "requires_farmer": True,
            "manual_checks": ["Crop must be notified by the State Government for the insured season."],
        },
    },
    {
        "scheme_id": "nsp-post-matric-sc",
        "scheme_name": "Post Matric Scholarship for SC Students",
        "department": "Ministry of Social Justice & Empowerment",
        "category": "Education & Learning",
        "level": "Central",
        "verification_status": "verified_official_reference",
        "source_url": "https://www.myscheme.gov.in/schemes/pmsfssd",
        "official_url": "https://scholarships.gov.in/",
        "last_verified": "2026-12-01",
        "benefits": [
            "Full tuition fee reimbursement for recognized post-matric courses",
            "Annual academic allowance / maintenance stipend via DBT",
        ],
        "required_documents": [
            "Aadhaar Card",
            "SC Caste Certificate",
            "Family Income Certificate",
            "Previous Year Marksheet",
            "Institute Fee Receipt & Bonafide Certificate",
            "Bank Passbook (Aadhaar-linked)",
        ],
        "criteria": {
            "min_age": 14,
            "max_age": 35,
            "max_annual_income": 250000,
            "allowed_social_categories": ["SC"],
            "requires_student": True,
            "requires_aadhaar_bank_link": True,
            "manual_checks": ["Applicant must be enrolled in a recognized post-matriculation institution."],
        },
    },
    {
        "scheme_id": "up-old-age-pension",
        "scheme_name": "Old Age Pension Scheme (IGNOAPS / State)",
        "department": "Social Welfare Department",
        "category": "Social welfare & Empowerment",
        "level": "State",
        "verification_status": "sample_dev_dataset",
        "source_url": "https://www.myscheme.gov.in/search?q=old+age+pension",
        "official_url": "https://sspy-up.gov.in/",
        "last_verified": "2026-12-01",
        "benefits": [
            "Monthly pension transferred directly to beneficiary bank account",
            "Additional financial security for eligible senior citizens",
        ],
        "required_documents": [
            "Aadhaar Card",
            "Age Proof / Date of Birth Certificate",
            "Income Certificate / BPL Card",
            "Domicile / Residence Proof",
            "Bank Passbook",
            "Passport-size Photograph",
        ],
        "criteria": {
            "min_age": 60,
            "max_annual_income": 100000,
            "income_or_bpl": True,
            "manual_checks": ["Must not already be receiving another government old-age pension."],
        },
    },
    {
        "scheme_id": "stand-up-india-women",
        "scheme_name": "Stand-Up India (Women & SC/ST Entrepreneurs)",
        "department": "Ministry of Finance (DFS)",
        "category": "Business & Entrepreneurship",
        "level": "Central",
        "verification_status": "verified_official_reference",
        "source_url": "https://www.myscheme.gov.in/schemes/sui",
        "official_url": "https://www.standupmitra.in/",
        "last_verified": "2026-12-01",
        "benefits": [
            "Composite bank loans between Rs 10 lakh and Rs 1 crore",
            "Supports greenfield enterprises in manufacturing, services, or trading",
        ],
        "required_documents": [
            "Aadhaar & PAN Card",
            "Business Project Report / Plan",
            "Identity & Address Proof",
            "Caste Certificate (if SC/ST applicant)",
            "Bank Statements (last 6 months)",
        ],
        "criteria": {
            "min_age": 18,
            "or_conditions": ["is_woman_entrepreneur", "social_category_sc_st"],
            "manual_checks": ["Enterprise must be a greenfield (first-time) venture with 51%+ shareholding by eligible applicant."],
        },
    },
    {
        "scheme_id": "pmay-housing",
        "scheme_name": "Pradhan Mantri Awas Yojana (PMAY)",
        "department": "Ministry of Housing & Urban Affairs / Rural Development",
        "category": "Housing & Shelter",
        "level": "Central",
        "verification_status": "verified_official_reference",
        "source_url": "https://www.myscheme.gov.in/search?q=PMAY",
        "official_url": "https://pmaymis.gov.in/",
        "last_verified": "2026-12-01",
        "benefits": [
            "Financial assistance / interest subsidy for building or purchasing a pucca house",
            "Priority support for BPL, EWS, and LIG households",
        ],
        "required_documents": [
            "Aadhaar Card",
            "Family Income Certificate / BPL Card",
            "Affidavit of No Pucca House",
            "Bank Account Passbook",
            "Land / Property Documents (if applicable)",
        ],
        "criteria": {
            "min_age": 18,
            "max_annual_income": 600000,
            "income_or_bpl": True,
            "manual_checks": ["Applicant's family must not own a pucca house anywhere in India."],
        },
    },
    {
        "scheme_id": "ayushman-bharat",
        "scheme_name": "Ayushman Bharat — PM-JAY",
        "department": "National Health Authority (NHA)",
        "category": "Health & Wellness",
        "level": "Central",
        "verification_status": "verified_official_reference",
        "source_url": "https://www.myscheme.gov.in/schemes/ab-pmjay",
        "official_url": "https://beneficiary.nha.gov.in/",
        "last_verified": "2026-12-01",
        "benefits": [
            "Health cover up to Rs 5 lakh per family per year for secondary & tertiary care",
            "Cashless treatment at empaneled public and private hospitals across India",
        ],
        "required_documents": [
            "Aadhaar Card",
            "Ration Card / BPL / SECC Family ID",
            "Active Mobile Number",
        ],
        "criteria": {
            "income_or_bpl": True,
            "max_annual_income": 250000,
            "manual_checks": ["Final eligibility depends on SECC-2011 / state beneficiary database verification."],
        },
    },
    {
        "scheme_id": "atal-pension-yojana",
        "scheme_name": "Atal Pension Yojana (APY)",
        "department": "PFRDA / Ministry of Finance",
        "category": "Banking,Financial Services and Insurance",
        "level": "Central",
        "verification_status": "verified_official_reference",
        "source_url": "https://www.myscheme.gov.in/schemes/apy",
        "official_url": "https://www.npscra.nsdl.co.in/scheme-details.php",
        "last_verified": "2026-12-01",
        "benefits": [
            "Guaranteed monthly pension of Rs 1,000 to Rs 5,000 after age 60",
            "Spouse & nominee protection under scheme rules",
        ],
        "required_documents": [
            "Aadhaar Card",
            "Savings Bank Account (Aadhaar-linked)",
            "Active Mobile Number",
        ],
        "criteria": {
            "min_age": 18,
            "max_age": 40,
            "requires_aadhaar_bank_link": True,
            "manual_checks": ["Subscriber must not be an income-tax payer (per PFRDA guidelines)."],
        },
    },
    {
        "scheme_id": "udid-disability-aid",
        "scheme_name": "ADIP / Disability Financial Assistance",
        "department": "Dept. of Empowerment of Persons with Disabilities",
        "category": "Social welfare & Empowerment",
        "level": "Central",
        "verification_status": "sample_dev_dataset",
        "source_url": "https://www.myscheme.gov.in/search?q=ADIP",
        "official_url": "https://www.swavlambancard.gov.in/",
        "last_verified": "2026-12-01",
        "benefits": [
            "Subsidized assistive devices and rehabilitation support",
            "Priority inclusion in state disability welfare pensions",
        ],
        "required_documents": [
            "Aadhaar Card",
            "Disability Certificate / UDID Card (40%+)",
            "Family Income Certificate",
            "Passport-size Photograph",
        ],
        "criteria": {
            "max_annual_income": 300000,
            "requires_disability_certificate": True,
            "manual_checks": ["Disability percentage (typically 40% or above) must be verified by medical authority."],
        },
    },
]


class EligibilityAssessmentStore:
    """Lightweight SQLite store (PostgreSQL-ready schema) for consented assessments."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS eligibility_assessments (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    profile_json TEXT NOT NULL,
                    summary_json TEXT NOT NULL,
                    user_id TEXT
                )
                """
            )
            cols = {row[1] for row in conn.execute("PRAGMA table_info(eligibility_assessments)").fetchall()}
            if "user_id" not in cols:
                conn.execute("ALTER TABLE eligibility_assessments ADD COLUMN user_id TEXT")
            conn.commit()

    def save(self, profile: UserEligibilityProfile, summary: dict[str, Any], user_id: str | None = None) -> str:
        assessment_id = str(uuid.uuid4())
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO eligibility_assessments (id, created_at, profile_json, summary_json, user_id) VALUES (?, ?, ?, ?, ?)",
                (
                    assessment_id,
                    datetime.now(timezone.utc).isoformat(),
                    profile.model_dump_json(),
                    json.dumps(summary),
                    user_id,
                ),
            )
            conn.commit()
        return assessment_id

    def list_by_user(self, user_id: str, limit: int = 20) -> list[dict[str, Any]]:
        capped = max(1, min(limit, 50))
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, profile_json, summary_json
                FROM eligibility_assessments
                WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (user_id, capped),
            ).fetchall()
        items: list[dict[str, Any]] = []
        for row_id, created_at, profile_json, summary_json in rows:
            items.append(
                {
                    "id": row_id,
                    "created_at": created_at,
                    "profile": json.loads(profile_json),
                    "summary": json.loads(summary_json),
                }
            )
        return items


def evaluate_scheme(profile: UserEligibilityProfile, scheme: dict[str, Any]) -> SchemeEligibilityResult:
    """Deterministically evaluate a single scheme against the user's profile."""
    c = scheme.get("criteria", {})
    matched: list[CriterionResult] = []
    unmatched: list[CriterionResult] = []
    verify: list[CriterionResult] = []

    def _record(item: CriterionResult) -> None:
        if item.outcome == "matched":
            matched.append(item)
        elif item.outcome in ("unmatched", "exclusion_triggered"):
            unmatched.append(item)
        else:
            verify.append(item)

    # 1. Age range (AND)
    if "min_age" in c or "max_age" in c:
        min_a = c.get("min_age")
        max_a = c.get("max_age")
        exp = (
            f"Age {min_a}–{max_a} years"
            if (min_a is not None and max_a is not None)
            else (f"Age ≥ {min_a} years" if min_a is not None else f"Age ≤ {max_a} years")
        )
        if profile.age is None:
            _record(CriterionResult(key="age", label="Age requirement", mandatory=True, outcome="missing", expected=exp, actual="Not provided"))
        else:
            ok = (min_a is None or profile.age >= min_a) and (max_a is None or profile.age <= max_a)
            _record(CriterionResult(key="age", label="Age requirement", mandatory=True, outcome="matched" if ok else "unmatched", expected=exp, actual=f"{profile.age} years"))

    # 2. Income OR BPL condition
    if c.get("income_or_bpl"):
        max_inc = c.get("max_annual_income", 250000)
        exp = f"Annual income ≤ Rs {max_inc:,} OR BPL card holder"
        if profile.is_bpl is True:
            _record(CriterionResult(key="income_or_bpl", label="Income / BPL status", mandatory=True, outcome="matched", expected=exp, actual="BPL card holder: Yes"))
        elif profile.annual_income is not None:
            ok = profile.annual_income <= max_inc
            _record(CriterionResult(key="income_or_bpl", label="Income / BPL status", mandatory=True, outcome="matched" if ok else "unmatched", expected=exp, actual=f"Rs {int(profile.annual_income):,}"))
        else:
            _record(CriterionResult(key="income_or_bpl", label="Income / BPL status", mandatory=True, outcome="missing", expected=exp, actual="Not provided"))
    elif "max_annual_income" in c:
        max_inc = c["max_annual_income"]
        exp = f"Annual family income ≤ Rs {max_inc:,}"
        if profile.annual_income is None:
            _record(CriterionResult(key="annual_income", label="Income limit", mandatory=True, outcome="missing", expected=exp, actual="Not provided"))
        else:
            ok = profile.annual_income <= max_inc
            _record(CriterionResult(key="annual_income", label="Income limit", mandatory=True, outcome="matched" if ok else "unmatched", expected=exp, actual=f"Rs {int(profile.annual_income):,}"))

    # 3. Social category
    if "allowed_social_categories" in c:
        allowed = [s.upper() for s in c["allowed_social_categories"]]
        exp = f"Social category: {', '.join(allowed)}"
        user_cat = (profile.social_category or "").strip().upper()
        if not user_cat:
            _record(CriterionResult(key="social_category", label="Social category", mandatory=True, outcome="missing", expected=exp, actual="Not provided"))
        else:
            ok = user_cat in allowed
            _record(CriterionResult(key="social_category", label="Social category", mandatory=True, outcome="matched" if ok else "unmatched", expected=exp, actual=user_cat))

    # 4. State eligibility
    if "eligible_states" in c:
        states = [s.lower() for s in c["eligible_states"]]
        exp = f"State: {', '.join(c['eligible_states'])}"
        user_st = (profile.state or "").strip().lower()
        ok = user_st in states or "all india" in states
        _record(CriterionResult(key="state", label="State eligibility", mandatory=True, outcome="matched" if ok else "unmatched", expected=exp, actual=profile.state or "Not provided"))

    # 5. Conditional boolean requirements
    bool_checks = [
        ("requires_farmer", profile.is_farmer, "Farmer status", "Must be a farmer"),
        ("requires_agricultural_land", profile.owns_agricultural_land, "Agricultural land ownership", "Must own agricultural land"),
        ("requires_student", profile.is_student, "Current student status", "Must be currently studying"),
        ("requires_disability_certificate", profile.has_disability_certificate, "Disability certificate / UDID", "Must hold a valid disability certificate"),
        ("requires_aadhaar_bank_link", profile.has_aadhaar_bank_link, "Aadhaar-linked bank account", "Required for DBT transfers"),
    ]
    for flag, val, label, exp in bool_checks:
        if c.get(flag):
            if val is None:
                _record(CriterionResult(key=flag, label=label, mandatory=True, outcome="missing", expected=exp, actual="Not provided"))
            else:
                _record(CriterionResult(key=flag, label=label, mandatory=True, outcome="matched" if val else "unmatched", expected=exp, actual="Yes" if val else "No"))

    # 6. OR conditions group (e.g., Stand-Up India: woman entrepreneur OR SC/ST)
    if "or_conditions" in c:
        opts = c["or_conditions"]
        is_we = profile.is_woman_entrepreneur
        user_cat = (profile.social_category or "").strip().upper()
        is_sc_st = user_cat in ("SC", "ST") if user_cat else None
        if (is_we is True) or (is_sc_st is True):
            actual_desc = "Woman entrepreneur" if is_we else f"Category {user_cat}"
            _record(CriterionResult(key="or_group", label="Priority applicant group", mandatory=True, outcome="matched", expected="Woman entrepreneur OR SC/ST applicant", actual=actual_desc))
        elif (is_we is None) and (is_sc_st is None):
            _record(CriterionResult(key="or_group", label="Priority applicant group", mandatory=True, outcome="missing", expected="Woman entrepreneur OR SC/ST applicant", actual="Not provided"))
        else:
            _record(CriterionResult(key="or_group", label="Priority applicant group", mandatory=True, outcome="unmatched", expected="Woman entrepreneur OR SC/ST applicant", actual="Neither selected"))

    # 7. Manual verification checks (never fabricate approval)
    for note in c.get("manual_checks", []):
        verify.append(
            CriterionResult(
                key="manual_check",
                label="Manual verification required",
                mandatory=False,
                outcome="verification_required",
                expected=note,
                actual="Verify on official portal",
            )
        )

    # Final status decision
    has_missing_mandatory = any(v.outcome == "missing" for v in verify)
    if unmatched:
        status: EligibilityStatus = "not_eligible"
    elif has_missing_mandatory:
        status = "potentially_eligible"
    else:
        status = "eligible"

    total_hard = len(matched) + len(unmatched) + sum(1 for v in verify if v.outcome == "missing")
    ratio = (len(matched) / total_hard) if total_hard else 1.0
    bonus = 15 if status == "eligible" else (5 if status == "potentially_eligible" else 0)
    relevance_score = min(100, int(round(ratio * 85 + bonus)))

    return SchemeEligibilityResult(
        scheme_id=scheme["scheme_id"],
        scheme_name=scheme["scheme_name"],
        department=scheme["department"],
        category=scheme["category"],
        level=scheme["level"],
        status=status,
        relevance_score=relevance_score,
        matching_criteria=matched,
        unmatched_criteria=unmatched,
        verification_items=verify,
        benefits=scheme["benefits"],
        required_documents=scheme["required_documents"],
        official_url=scheme["official_url"],
        source_url=scheme["source_url"],
        last_verified=scheme["last_verified"],
        verification_status=scheme["verification_status"],
    )


def evaluate_all_schemes(
    profile: UserEligibilityProfile,
    scheme_ids: list[str] | None = None,
) -> dict[str, Any]:
    targets = ELIGIBILITY_SCHEMES
    if scheme_ids:
        id_set = {s.strip().lower() for s in scheme_ids if s.strip()}
        targets = [s for s in ELIGIBILITY_SCHEMES if s["scheme_id"].lower() in id_set]

    results = [evaluate_scheme(profile, s) for s in targets]
    status_order = {"eligible": 0, "potentially_eligible": 1, "not_eligible": 2}
    results.sort(key=lambda r: (status_order[r.status], -r.relevance_score, r.scheme_name))

    counts = {
        "total_checked": len(results),
        "eligible": sum(1 for r in results if r.status == "eligible"),
        "potentially_eligible": sum(1 for r in results if r.status == "potentially_eligible"),
        "not_eligible": sum(1 for r in results if r.status == "not_eligible"),
    }

    return {
        "applicant_name": profile.full_name,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "counts": counts,
        "results": [r.model_dump() for r in results],
        "disclaimer": "This is an automated rule-based pre-check and does not guarantee government approval.",
    }
