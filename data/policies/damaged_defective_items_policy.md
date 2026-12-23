# Damaged, Defective, and Incorrect Items Policy

> **Disclaimer:** This is a fictional demonstration policy created solely for testing and learning within VIRA AI – RefundFlow AI. It is not legal advice and must not be represented as a real company policy.

- **Policy ID:** `POL-DMG-003`
- **Version:** `1.0`
- **Effective Date:** `2026-12-18`
- **Scope:** Reporting windows, evidence handling, seller responsibility assessment, and fraud escalation for damaged, defective, or incorrect deliveries.

---

## 1. Purpose and Scope

This policy governs refund requests where a customer reports that an order arrived **damaged**, **defective**, or **incorrect** (wrong item, wrong variant, or missing components). It complements `POL-GEN-001`, `POL-RET-002`, and `POL-EVD-004`.

---

## 2. Reporting Window for Damaged, Defective, or Incorrect Items

- Customers should report **visible damage, manufacturing defects, or incorrect items within 7 calendar days of delivery** under this sample policy.
- This 7-calendar-day reporting window enables timely carrier and fulfillment investigation and operates within the broader 30-calendar-day refund framework (`POL-GEN-001`).
- **Late Reporting Exception:** Reports submitted after 7 calendar days (for example, latent defects discovered later within the 30-day window) must **not** be automatically approved; they must be routed for **Manual Review** by an Authorized Human Reviewer to assess facts and seller responsibility.

---

## 3. Evidence Request and Missing Evidence Handling

- Where appropriate, the system or reviewer should request **clear photographs** of the item/packaging and **verified order information** in accordance with `POL-EVD-004`.
- **Missing Evidence Rule:** Missing or incomplete evidence must lead to an **Evidence Request** to the customer or **Manual Review** by an Authorized Human Reviewer.
- A refund request for a damaged, defective, or incorrect item must **never be automatically rejected solely because evidence has not yet been provided**.

---

## 4. Seller Responsibility Evaluation

- **Seller Responsibility** must be evaluated before deciding refund eligibility, including whether:
  1. The wrong item or variant was fulfilled by the seller.
  2. The item had a pre-existing manufacturing defect.
  3. Transit damage occurred prior to confirmed customer delivery.
- When Seller Responsibility is confirmed by an Authorized Human Reviewer:
  - The item is eligible for full refund consideration even if packaging was opened for inspection (`POL-RET-002`), and
  - Original shipping charges are refundable (`POL-RET-002`).
- Confirmed Final Sale or excluded-category items that arrive defective, damaged, or incorrect are eligible for **Manual Review** under Seller Responsibility exceptions (`POL-RET-002`).

---

## 5. Suspected Fraud and Abuse Handling

- Any refund request exhibiting indicators of **suspected fraud** (such as altered images, mismatched product serials/packaging, repeated identical claims, or contradictory evidence) must be **routed for Authorized Human Review**.
- AI fraud signals are advisory only; AI agents must **not** independently approve payments or permanently blacklist customers without human review.

---

## 6. Uncovered Cases and Fallback Rule

- If a damage, defect, or fulfillment issue is not explicitly covered by this document, the RAG system must return **insufficient policy information**, must not fabricate rules, and must recommend **Manual Review** by an Authorized Human Reviewer.
