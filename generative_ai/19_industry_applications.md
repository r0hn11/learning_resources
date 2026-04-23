# Industry Applications

> **Category:** Industry & Practice
> **Prerequisites:** [[06_large_language_models]], [[12_rag_and_grounding]], [[17_mlops_and_deployment]], [[18_ethics_safety_governance]]

Generative AI is not a uniform technology applied uniformly across industries. Each sector presents a distinct combination of use cases, data modalities, regulatory constraints, tolerance for error, and incumbent workflow patterns. This chapter surveys the most consequential deployments across healthcare, finance, legal, retail, manufacturing, customer service, and human resources — grounding each in practical implementation details, compliance considerations, and known risks.

---

## Healthcare

### Use Cases

- **Clinical note generation** — ambient AI (Nuance DAX, Suki) transcribes physician-patient conversations and auto-generates structured clinical notes (SOAP format) in the EHR, reducing documentation burden by 50-70%.
- **Medical literature synthesis** — summarize clinical trial results, systematic reviews, and case reports for evidence-based decision support.
- **Patient communication** — draft discharge summaries in plain language, generate personalized care instructions, answer patient FAQ via AI-powered portals.
- **Radiology report assistance** — LLM co-pilots draft radiology reports from structured DICOM metadata and prior reports; radiologists review and sign.
- **Clinical trial matching** — match patients to eligible trials by comparing structured EHR data against trial eligibility criteria.
- **Drug interaction checking** — generate narrative explanations of drug-drug interactions flagged by structured clinical decision support systems.

### Risks and Compliance

Healthcare is perhaps the highest-stakes domain for AI deployment. Errors are consequential; hallucinated drug dosages or fabricated diagnostic criteria can directly harm patients.

Key regulations:
- **HIPAA** (US) — PHI must not leave compliant infrastructure; LLM providers must sign Business Associate Agreements (BAAs).
- **FDA oversight** — AI/ML-based Software as a Medical Device (SaMD) may require 510(k) clearance or De Novo authorization. The FDA's 2021 Action Plan for AI/ML-based SaMD introduced the concept of "predetermined change control plans" for models that update post-deployment.
- **EU MDR / IVDR** — analogous European regulation for medical devices including diagnostic AI.

### Code: Clinical Note Summarization with Structured Output

```python
import anthropic
from pydantic import BaseModel, Field
from typing import Optional
import json

client = anthropic.Anthropic()

class SOAPNote(BaseModel):
    subjective: str = Field(description="Patient's reported symptoms, history, and chief complaint")
    objective: str = Field(description="Objective findings: vitals, physical exam, lab results")
    assessment: str = Field(description="Clinical assessment and differential diagnosis")
    plan: str = Field(description="Treatment plan, medications, follow-up instructions")
    icd10_codes: list[str] = Field(description="Suggested ICD-10 diagnosis codes", default_factory=list)
    follow_up_days: Optional[int] = Field(description="Days until recommended follow-up", default=None)

SYSTEM_PROMPT = """You are a clinical documentation assistant. Your task is to transform
raw visit transcripts into structured SOAP notes. Be precise and clinically accurate.
Do not infer or fabricate information not present in the transcript.
If information for a field is absent from the transcript, state 'Not documented.'
Always output valid JSON matching the provided schema."""

def generate_soap_note(transcript: str, patient_context: dict) -> SOAPNote:
    """
    Generate a structured SOAP note from a visit transcript.

    Args:
        transcript: Raw physician-patient conversation transcript.
        patient_context: Dict with patient age, sex, problem list, current medications.

    Returns:
        Structured SOAPNote object.
    """
    schema = SOAPNote.model_json_schema()

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=2048,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": f"""Patient context:
Age: {patient_context.get('age')} | Sex: {patient_context.get('sex')}
Problem list: {', '.join(patient_context.get('problems', []))}
Current medications: {', '.join(patient_context.get('medications', []))}

Visit transcript:
{transcript}

Return a JSON object matching this schema:
{json.dumps(schema, indent=2)}"""
        }]
    )

    raw = response.content[0].text.strip()
    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]

    return SOAPNote.model_validate_json(raw)


# Example usage (de-identified synthetic data)
if __name__ == "__main__":
    transcript = """
    Doctor: Good morning. What brings you in today?
    Patient: I've had a persistent cough for about two weeks now. It's worse at night.
    Doctor: Any fever, shortness of breath, or chest pain?
    Patient: No fever. Some mild shortness of breath when I climb stairs, but no chest pain.
    Doctor: Any recent sick contacts or travel?
    Patient: My grandson had a cold about three weeks ago.
    Doctor: I'm going to listen to your lungs. [Exam] Breath sounds are diminished in the
    right lower lobe. Mild wheezing bilaterally. Oxygen sat is 96% on room air.
    Temperature 37.2, blood pressure 128/82, heart rate 78.
    I think you may have bronchitis. I'm going to prescribe azithromycin 500mg day one,
    then 250mg days two through five. Also an albuterol inhaler for the wheezing.
    Come back in two weeks if you're not improving.
    """

    patient = {
        "age": 68,
        "sex": "Male",
        "problems": ["Hypertension", "Type 2 diabetes"],
        "medications": ["Metformin 1000mg BID", "Lisinopril 10mg QD"],
    }

    note = generate_soap_note(transcript, patient)
    print("=== Generated SOAP Note ===")
    print(f"S: {note.subjective}\n")
    print(f"O: {note.objective}\n")
    print(f"A: {note.assessment}\n")
    print(f"P: {note.plan}\n")
    print(f"ICD-10: {', '.join(note.icd10_codes)}")
```

---

## Finance

### Use Cases

- **Risk analysis and reporting** — summarize risk exposure narratives from structured portfolio data; generate MD&A (Management Discussion & Analysis) drafts.
- **Fraud detection narrative generation** — translate fraud detection model outputs (feature importances, anomaly scores) into human-readable case narratives for fraud investigators.
- **Financial report generation** — auto-draft earnings summaries, credit memos, and regulatory filings from structured financial data.
- **Market sentiment analysis** — extract sentiment and key claims from earnings call transcripts, analyst reports, and news feeds.
- **Regulatory compliance** — monitor internal communications and client-facing documents for policy violations (e.g., Reg FD, MiFID II suitability requirements).
- **Personalized financial advice** — generate personalized portfolio commentary for wealth management clients at scale.

### Risks and Compliance

- **Model risk management (SR 11-7)** — US Federal Reserve guidance requires rigorous model validation, documentation, and ongoing monitoring for all quantitative models used in risk and financial decisions.
- **FINRA / SEC** — AI-generated financial advice may constitute investment advice; disclosure and supervision requirements apply.
- **Hallucination in financial contexts** — fabricated financial figures in client-facing documents can constitute material misstatement with legal consequences.

### Code: Fraud Narrative Generation

```python
from anthropic import Anthropic
from dataclasses import dataclass
from typing import Optional
import json

client = Anthropic()

@dataclass
class FraudAlert:
    transaction_id: str
    amount: float
    currency: str
    merchant: str
    merchant_category: str
    transaction_time: str
    cardholder_location: str
    transaction_location: str
    velocity_score: float       # 0-100: recent transaction frequency anomaly
    distance_score: float       # 0-100: geographic impossibility score
    behavioral_score: float     # 0-100: deviation from cardholder spending patterns
    overall_fraud_score: float  # 0-100: composite fraud probability
    previous_declines: int
    account_age_days: int

def generate_fraud_narrative(alert: FraudAlert, threshold: float = 70.0) -> dict:
    """
    Generate a structured fraud investigation narrative from detection model outputs.
    Returns a dict with narrative text and recommended action.
    """
    risk_factors = []
    if alert.velocity_score > 60:
        risk_factors.append(f"elevated transaction velocity (score: {alert.velocity_score:.0f}/100)")
    if alert.distance_score > 50:
        risk_factors.append(f"geographic anomaly — cardholder in {alert.cardholder_location}, "
                           f"transaction in {alert.transaction_location} (score: {alert.distance_score:.0f}/100)")
    if alert.behavioral_score > 60:
        risk_factors.append(f"significant behavioral deviation (score: {alert.behavioral_score:.0f}/100)")
    if alert.previous_declines > 2:
        risk_factors.append(f"{alert.previous_declines} recent declined transactions")

    prompt = f"""You are a fraud analyst assistant. Based on the following fraud detection
signals, write a concise, factual investigation narrative (3-5 sentences) suitable for
a fraud analyst to review. Do not speculate beyond the provided data.

Transaction: {alert.transaction_id}
Amount: {alert.currency} {alert.amount:,.2f}
Merchant: {alert.merchant} ({alert.merchant_category})
Time: {alert.transaction_time}
Overall fraud score: {alert.overall_fraud_score:.1f}/100
Account age: {alert.account_age_days} days

Risk factors detected:
{chr(10).join(f'- {rf}' for rf in risk_factors)}

Write the narrative, then recommend one of: [BLOCK, STEP_UP_AUTH, FLAG_FOR_REVIEW, APPROVE]"""

    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}]
    )

    narrative_text = response.content[0].text

    # Parse recommendation from last line
    lines = narrative_text.strip().split('\n')
    recommendation = "FLAG_FOR_REVIEW"  # default
    for action in ["BLOCK", "STEP_UP_AUTH", "FLAG_FOR_REVIEW", "APPROVE"]:
        if action in narrative_text:
            recommendation = action
            break

    return {
        "transaction_id": alert.transaction_id,
        "fraud_score": alert.overall_fraud_score,
        "recommendation": recommendation,
        "narrative": narrative_text,
        "risk_factors": risk_factors,
        "auto_blocked": alert.overall_fraud_score >= threshold,
    }
```

---

## Legal

### Use Cases

- **Contract review and analysis** — flag non-standard clauses, missing provisions, and unfavorable terms against a playbook; summarize obligations and risks.
- **Legal research** — synthesize relevant case law and statutes from structured legal databases (Westlaw, Lexis); surface applicable precedents.
- **Document drafting** — first-draft NDAs, MSAs, employment agreements from templates with jurisdiction-specific customization.
- **Due diligence** — extract key representations, warranties, and conditions from large document sets in M&A transactions.
- **Compliance monitoring** — continuously monitor regulatory updates and assess impact on the organization's policies and contracts.

### Risks and Compliance

- **Unauthorized practice of law (UPL)** — AI systems cannot replace licensed attorneys for legal advice; appropriate disclaimers and human review are mandatory.
- **Hallucinated case citations** — a documented failure mode (see *Mata v. Avianca*, 2023) in which attorneys submitted AI-generated briefs citing fabricated cases. Verification against authoritative legal databases is non-negotiable.
- **Privilege** — attorney-client privileged documents must not be processed through third-party AI services without appropriate data processing agreements.

### Code: Contract Clause Extraction

```python
from anthropic import Anthropic
from pydantic import BaseModel, Field
from typing import Optional
import json

client = Anthropic()

class ContractClause(BaseModel):
    clause_type: str
    present: bool
    text_excerpt: Optional[str] = None
    assessment: str  # "standard", "favorable", "unfavorable", "missing", "unclear"
    notes: Optional[str] = None

class ContractAnalysis(BaseModel):
    contract_type: str
    governing_law: Optional[str] = None
    effective_date: Optional[str] = None
    clauses: list[ContractClause]
    overall_risk: str  # "low", "medium", "high"
    key_concerns: list[str]
    recommended_actions: list[str]

PLAYBOOK_CLAUSES = [
    "Limitation of Liability",
    "Indemnification",
    "Intellectual Property Ownership",
    "Data Privacy and Security",
    "Termination for Convenience",
    "Governing Law and Jurisdiction",
    "Dispute Resolution / Arbitration",
    "Non-Solicitation",
    "Confidentiality / NDA",
    "Payment Terms and Late Fees",
]

def analyze_contract(contract_text: str, counterparty_role: str = "vendor") -> ContractAnalysis:
    """
    Analyze a contract against a standard playbook.

    Args:
        contract_text: Full text of the contract.
        counterparty_role: "vendor", "customer", "partner" — affects perspective of assessment.

    Returns:
        Structured ContractAnalysis.
    """
    clauses_list = "\n".join(f"- {c}" for c in PLAYBOOK_CLAUSES)
    schema = ContractAnalysis.model_json_schema()

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=4096,
        messages=[{
            "role": "user",
            "content": f"""Analyze the following contract from our perspective as the
{counterparty_role}. For each clause type in our standard playbook, determine:
1. Whether it is present
2. A brief text excerpt (max 100 words) if present
3. Assessment: "standard" (market-standard terms), "favorable" (benefits us),
   "unfavorable" (harmful to us), "missing" (absent but should be present), or "unclear"
4. Any material notes

Playbook clauses to assess:
{clauses_list}

Also identify: contract type, governing law, effective date, overall risk level,
key concerns, and recommended negotiation actions.

Return valid JSON matching this schema:
{json.dumps(schema, indent=2)}

CONTRACT TEXT:
{contract_text[:15000]}"""  # Truncate for context limits; chunk for longer contracts
        }]
    )

    raw = response.content[0].text.strip()
    if raw.startswith("```"):
        raw = "\n".join(raw.split("\n")[1:-1])
    if raw.startswith("json\n"):
        raw = raw[5:]

    return ContractAnalysis.model_validate_json(raw)


def format_contract_report(analysis: ContractAnalysis) -> str:
    lines = [
        f"CONTRACT ANALYSIS REPORT",
        f"{'='*50}",
        f"Type: {analysis.contract_type}",
        f"Governing Law: {analysis.governing_law or 'Not specified'}",
        f"Overall Risk: {analysis.overall_risk.upper()}",
        "",
        "KEY CONCERNS:",
        *[f"  • {c}" for c in analysis.key_concerns],
        "",
        "RECOMMENDED ACTIONS:",
        *[f"  {i+1}. {a}" for i, a in enumerate(analysis.recommended_actions)],
        "",
        "CLAUSE REVIEW:",
    ]
    for clause in analysis.clauses:
        status_icon = {"standard": "✓", "favorable": "+", "unfavorable": "!",
                      "missing": "X", "unclear": "?"}.get(clause.assessment, "?")
        lines.append(f"  [{status_icon}] {clause.clause_type}: {clause.assessment.upper()}")
        if clause.notes:
            lines.append(f"      Note: {clause.notes}")

    return "\n".join(lines)
```

---

## Retail and E-Commerce

### Use Cases

- **Product description generation** — generate unique, SEO-optimized product descriptions from structured attributes at catalog scale (millions of SKUs).
- **Personalized recommendations** — generate narrative explanations for recommendation engine outputs ("We think you'll love this because...").
- **Customer review summarization** — distill hundreds of reviews into structured pros/cons and feature-level sentiment.
- **Visual merchandising** — generate alt text, style descriptions, and outfit suggestions from product images.
- **Dynamic pricing narratives** — explain pricing changes to customers in natural language.

### Risks

Inaccurate product descriptions can constitute deceptive trade practices under FTC guidelines. Review hallucinated specifications (dimensions, materials, compatibility) before publication. Implement structured output validation against product database fields.

---

## Manufacturing

### Use Cases

- **Predictive maintenance documentation** — generate maintenance work orders and root cause analysis reports from sensor data and maintenance logs.
- **Quality control narrative** — translate statistical process control (SPC) anomalies into actionable maintenance instructions.
- **Technical documentation** — auto-generate or update equipment manuals from engineering change orders.
- **Safety incident reporting** — draft OSHA-compliant incident reports from structured field data.
- **Supply chain risk narratives** — synthesize supplier risk intelligence from multiple feeds into executive briefings.

---

## Customer Service

AI-powered contact center solutions handle 60-80% of tier-1 support volume without human intervention. The architecture typically involves:

1. **Intent classification** — route incoming queries to the appropriate knowledge domain.
2. **RAG retrieval** — pull relevant policies, product documentation, and order data.
3. **Response generation** — produce contextually appropriate, on-brand responses.
4. **Escalation detection** — identify frustrated customers, complex issues, or policy edge cases for human handoff.
5. **Post-contact summarization** — auto-generate case notes for CRM systems.

Sentiment analysis monitors conversation tone in real time; agents exceeding frustration thresholds are flagged for supervisor review.

---

## Human Resources

### Use Cases

- **Job description generation** — create inclusive, structured job descriptions from role requirements.
- **Resume screening** — extract structured competencies from unstructured resume text; rank candidates against job criteria.
- **Interview question generation** — generate behavioral interview questions tailored to role and competency framework.
- **Onboarding content** — personalize onboarding materials to role, team, and learning style.
- **Policy Q&A** — internal HR chatbots answer employee policy questions using RAG over the employee handbook.

### Risks and Compliance

HR AI carries the highest regulatory exposure after healthcare. Resume screening and candidate assessment tools are subject to:
- **EEOC scrutiny** — adverse impact analysis required; see [[18_ethics_safety_governance]] for fairness audit methodology.
- **NYC Local Law 144** — requires independent bias audit before deploying automated employment decision tools in New York City.
- **Illinois AEIA** — disclosure and data retention requirements for AI video interview analysis.

Human review must be mandatory for any AI-assisted employment decision. AI should augment, not replace, human judgment in hiring, termination, and performance evaluation.

---

## Notes & Gaps

- **Scientific research applications** — AlphaFold for protein structure, generative molecular design (e.g., RFDiffusion), and AI-accelerated materials discovery are rapidly evolving areas not covered in detail here.
- **Education** — adaptive learning platforms and AI tutoring (Khan Academy Khanmigo, Duolingo Max) deserve their own treatment.
- **Government and public sector** — AI procurement frameworks, NIST AI RMF adoption, and use in law enforcement and benefits administration involve distinct regulatory considerations.
- **Agriculture** — crop yield prediction and precision agriculture AI are emerging but not yet as mature as the sectors covered above.

---

*Cross-references: [[12_rag_and_grounding]] — retrieval architecture for domain-specific deployments; [[18_ethics_safety_governance]] — bias auditing, HIPAA, regulatory frameworks; [[17_mlops_and_deployment]] — production infrastructure; [[14_ai_agents_and_tool_use]] — agentic automation of multi-step business workflows.*
