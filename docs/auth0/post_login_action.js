/**
 * RefundFlow AI (VIRA AI) — Auth0 Post-Login Action (Multi-Role Privileged Support)
 *
 * Security invariants:
 * - Reads roles strictly from Auth0 RBAC (`event.authorization.roles`) and admin-managed `app_metadata`.
 * - Never reads `user_metadata`, query params, or client-submitted inputs for roles or identity claims.
 * - Assigns `["customer"]` only when zero trusted role assignments exist.
 * - Fails closed on any unknown role, empty/whitespace role string, or invalid role data type.
 * - Blocks `customer` from coexisting with privileged roles (`admin`, `human_reviewer`, `finance_reviewer`).
 * - Requires a valid non-AI `app_metadata.reviewer_id` whenever `human_reviewer` or `finance_reviewer` is granted.
 * - Omits `${NAMESPACE}/email` when email is unavailable rather than emitting `null`.
 * - Never emits `customer_id` (resolved server-side by FastAPI from PostgreSQL).
 */
exports.onExecutePostLogin = async (event, api) => {
  const NAMESPACE = "https://refundflow-ai";
  const PRIVILEGED_ORDER = ["admin", "finance_reviewer", "human_reviewer"];
  const ALLOWED_ROLES = new Set([...PRIVILEGED_ORDER, "customer"]);

  const appMeta =
    event?.user && typeof event.user.app_metadata === "object" && event.user.app_metadata !== null
      ? event.user.app_metadata
      : {};

  // Validate trusted role containers fail-closed before collecting entries.
  const rawRoleSources = [];

  if (event?.authorization !== undefined && event.authorization !== null) {
    if (typeof event.authorization !== "object" || Array.isArray(event.authorization)) {
      api.access.deny("Invalid authorization context.");
      return;
    }
    const authzRoles = event.authorization.roles;
    if (authzRoles !== undefined && authzRoles !== null) {
      if (!Array.isArray(authzRoles)) {
        api.access.deny("Invalid RBAC roles configuration.");
        return;
      }
      rawRoleSources.push(...authzRoles);
    }
  }

  if (Object.prototype.hasOwnProperty.call(appMeta, "roles") && appMeta.roles !== undefined && appMeta.roles !== null) {
    if (!Array.isArray(appMeta.roles)) {
      api.access.deny("Invalid app_metadata.roles configuration.");
      return;
    }
    rawRoleSources.push(...appMeta.roles);
  }

  if (Object.prototype.hasOwnProperty.call(appMeta, "role") && appMeta.role !== undefined && appMeta.role !== null) {
    if (typeof appMeta.role !== "string") {
      api.access.deny("Invalid app_metadata.role configuration.");
      return;
    }
    rawRoleSources.push(appMeta.role);
  }

  // Every provided role must be a non-empty canonical role; never ignore unknown or invalid values.
  const recognized = new Set();
  for (const item of rawRoleSources) {
    if (typeof item !== "string") {
      api.access.deny("Invalid role claim type in trusted role assignment.");
      return;
    }
    const normalized = item.trim().toLowerCase();
    if (!normalized || !ALLOWED_ROLES.has(normalized)) {
      api.access.deny("Unrecognized or empty role in trusted role assignment.");
      return;
    }
    recognized.add(normalized);
  }

  // Default self-signup users with zero trusted role assignments to `customer` only.
  let finalRoles;
  if (recognized.size === 0) {
    finalRoles = ["customer"];
  } else {
    const hasCustomer = recognized.has("customer");
    const privilegedRoles = PRIVILEGED_ORDER.filter((r) => recognized.has(r));

    if (hasCustomer && privilegedRoles.length > 0) {
      api.access.deny("Conflicting role configuration: customer cannot be combined with privileged roles.");
      return;
    }

    finalRoles = hasCustomer ? ["customer"] : privilegedRoles;
  }

  // Validate trusted app_metadata.reviewer_id before emitting any claims whenever reviewer/finance is granted.
  const needsReviewerId =
    finalRoles.includes("human_reviewer") || finalRoles.includes("finance_reviewer");
  let validatedReviewerId = null;
  if (needsReviewerId) {
    const rawReviewerId =
      typeof appMeta.reviewer_id === "string" ? appMeta.reviewer_id.trim() : "";
    const lowerReviewerId = rawReviewerId.toLowerCase();
    if (
      !rawReviewerId ||
      rawReviewerId.length > 100 ||
      /^ai(?:$|[_-])/.test(lowerReviewerId) ||
      lowerReviewerId === "human_review_queue"
    ) {
      api.access.deny("Valid admin-assigned reviewer_id is required for reviewer or finance access.");
      return;
    }
    validatedReviewerId = rawReviewerId;
  }

  // Emit verified Access Token claims consumed by FastAPI OIDCJWTAuthenticator.
  api.accessToken.setCustomClaim(`${NAMESPACE}/roles`, finalRoles);
  if (typeof event?.user?.email === "string" && event.user.email.trim()) {
    api.accessToken.setCustomClaim(`${NAMESPACE}/email`, event.user.email.trim().toLowerCase());
  }
  api.accessToken.setCustomClaim(
    `${NAMESPACE}/email_verified`,
    Boolean(event?.user?.email_verified === true)
  );
  if (typeof event?.user?.name === "string" && event.user.name.trim()) {
    api.accessToken.setCustomClaim(`${NAMESPACE}/name`, event.user.name.trim());
  }
  if (validatedReviewerId) {
    api.accessToken.setCustomClaim(`${NAMESPACE}/reviewer_id`, validatedReviewerId);
  }
};
