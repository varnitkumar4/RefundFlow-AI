# General Refund Policy

> **Disclaimer:** This is a fictional demonstration policy created solely for testing and learning within VIRA AI – RefundFlow AI. It is not legal advice and must not be represented as a real company policy.

- **Policy ID:** `POL-GEN-001`
- **Version:** `1.0`
- **Effective Date:** `2026-12-18`
- **Scope:** Standard refund eligibility window, human-in-the-loop governance, processing initiation, and settlement disclaimers.

---

## 1. Purpose and Scope

This General Refund Policy establishes the baseline rules for evaluating customer refund requests in RefundFlow AI. It works alongside `POL-RET-002` (Return and Refund Conditions), `POL-DMG-003` (Damaged, Defective, and Incorrect Items Policy), and `POL-EVD-004` (Refund Evidence Requirements).

---

## 2. Standard Refund Request Window

- Customers may submit a standard refund request within **30 calendar days from delivery**.
- Requests for visible shipping damage, manufacturing defects, or incorrect items are additionally governed by the **7-calendar-day reporting window** in `POL-DMG-003`.
- Requests submitted outside the applicable window are not automatically approved and must be evaluated under exception criteria or routed for **Manual Review** by an **Authorized Human Reviewer**.

---

## 3. Eligibility Criteria

- Refund eligibility depends on:
  1. Verified order ownership and valid settled payment transaction.
  2. Product condition upon return or inspection (`POL-RET-002`).
  3. Compliance with the applicable reporting window and category exclusions (`POL-RET-002` and `POL-DMG-003`).
  4. Submission of sufficient supporting evidence (`POL-EVD-004`).
- Meeting eligibility criteria establishes a recommendation only and does not guarantee automatic payout.

---

## 4. Mandatory Human-in-the-Loop Governance

- **All refund approvals and rejections are subject to review and final decision by an Authorized Human Reviewer.**
- **AI recommendations, eligibility scores, and policy retrieval outputs cannot independently approve, reject, or execute any refund payment.**
- Automated workflows may route requests to `Manual Review` or `Evidence Request`, but payment execution is strictly prohibited until explicit authorization from a verified human reviewer is recorded.

---

## 5. Refund Processing and Settlement

- Refund processing begins only **after**:
  1. Explicit approval by an Authorized Human Reviewer, and
  2. Completion of any required product return, evidence verification, or inspection.
- Once initiated, **bank and payment provider settlement times are outside the company's control**.
- Policy responses and customer notifications must never promise a specific bank settlement timeframe unless verified external settlement data is available.

---

## 6. Uncovered Cases and Fallback Rule

- If a customer scenario, product category, or edge case is **not explicitly covered** by this policy or its companion policies (`POL-RET-002`, `POL-DMG-003`, `POL-EVD-004`):
  - The RAG system must report **insufficient policy information**.
  - The system must **not invent or extrapolate** undocumented refund windows, percentage limits, or rules.
  - The refund request must be routed to **Manual Review** by an Authorized Human Reviewer.
