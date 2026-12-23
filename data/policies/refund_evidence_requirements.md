# Refund Evidence Requirements

> **Disclaimer:** This is a fictional demonstration policy created solely for testing and learning within VIRA AI – RefundFlow AI. It is not legal advice and must not be represented as a real company policy.

- **Policy ID:** `POL-EVD-004`
- **Version:** `1.0`
- **Effective Date:** `2026-12-18`
- **Scope:** Required verification inputs, supporting evidence types, relevance standards, and handling of missing or inconclusive evidence.

---

## 1. Purpose and Scope

This policy defines the minimum verification and supporting evidence standards required to evaluate refund requests in RefundFlow AI. It supports `POL-GEN-001`, `POL-RET-002`, and `POL-DMG-003`.

---

## 2. Mandatory Order and Customer Verification

Every refund request requires:

1. **Valid Order ID** matching an existing order record.
2. **Customer and Order Verification** confirming the refund requester owns the order and the underlying payment transaction is verified and settled.

Requests failing basic order or payment verification cannot proceed to approval and are handled by verification business rules (`POL-GEN-001`).

---

## 3. Core Evidence Inputs

Depending on the refund reason, the following evidence should be collected:

1. **Description of the Issue:** A clear customer explanation describing why a refund is requested (for example, item condition, defect behavior, or wrong item received).
2. **Product Photographs:** Clear photographs showing the damage, defect, wrong item label, or product condition whenever damage, defect, or condition issues are claimed (`POL-DMG-003`).
3. **Delivery and Packaging Evidence:** Relevant shipping labels, outer box damage photos, carrier delivery records, or unboxing evidence when available, particularly for transit damage or missing-item claims.

---

## 4. Evidence Relevance Standard

- All submitted evidence must be **relevant to the specific refund request, order, and item** under review.
- Unrelated photographs, generic stock images, blurry/unreadable captures, or evidence belonging to a different order do not satisfy evidence requirements.
- If submitted evidence appears mismatched, altered, or suspicious, the request must be routed for **Authorized Human Review** (`POL-DMG-003`).

---

## 5. Missing or Inconclusive Evidence Handling

- If required evidence is **missing, incomplete, or inconclusive**:
  - The system must issue an **Evidence Request** to the customer or route the case for **Manual Review** by an Authorized Human Reviewer.
  - Missing or inconclusive evidence must **not** trigger automatic refund approval or automatic payment execution.
  - Consistent with `POL-DMG-003`, missing evidence on an otherwise valid claim should result in an Evidence Request or Manual Review rather than automatic rejection.

---

## 6. Governance and Uncovered Cases

- Only an **Authorized Human Reviewer** may determine final approval or rejection once evidence is reviewed (`POL-GEN-001`).
- If an evidence scenario is not explicitly covered by this policy, the RAG system must return **insufficient policy information**, avoid inventing requirements, and recommend **Manual Review**.
