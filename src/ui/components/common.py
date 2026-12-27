"""Shared Stripe/Linear/Vercel-inspired SaaS dark design system and UI components."""

import html
from typing import Any

import streamlit as st

from src.ui.api_client import ViraAPIClient, ViraAPIError

_STATUS_BADGE_MAP: dict[str, tuple[str, str]] = {
    "healthy": ("🟢", "Healthy"),
    "degraded": ("🟡", "Degraded"),
    "unhealthy": ("🔴", "Unhealthy"),
    "pending": ("🟡", "Pending"),
    "under_review": ("🔵", "Under Review"),
    "pending_approval": ("🟣", "Pending Human Approval"),
    "awaiting_human_approval": ("🟣", "Awaiting Human Approval"),
    "manual_review_required": ("🟠", "Manual Review Required"),
    "awaiting_evidence": ("🟠", "Awaiting Evidence"),
    "awaiting_customer_evidence": ("🟠", "Awaiting Evidence"),
    "approved": ("🟢", "Approved"),
    "executed": ("🟢", "Executed"),
    "completed": ("🟢", "Completed"),
    "refunded": ("🟢", "Refunded"),
    "payment_succeeded": ("🟢", "Payment Succeeded"),
    "failed": ("🔴", "Failed"),
    "rejected": ("🔴", "Rejected"),
    "manual_reconciliation": ("🟠", "Manual Reconciliation"),
    "manual_reconciliation_required": ("🟠", "Manual Reconciliation Required"),
    "escalated": ("🔴", "Escalated to Finance"),
    "escalated_to_finance": ("🔴", "Escalated to Finance"),
    "open": ("🟡", "Open"),
    "assigned": ("🔵", "Assigned"),
    "investigating": ("🟣", "Investigating"),
    "resolved": ("🟢", "Resolved"),
}

_STATUS_TONE_MAP: dict[str, str] = {
    "healthy": "success",
    "approved": "success",
    "executed": "success",
    "completed": "success",
    "refunded": "success",
    "payment_succeeded": "success",
    "resolved": "success",
    "ok": "success",
    "true": "success",
    "low": "success",
    "degraded": "warning",
    "pending": "warning",
    "manual_review_required": "warning",
    "awaiting_evidence": "warning",
    "awaiting_customer_evidence": "warning",
    "manual_reconciliation": "warning",
    "manual_reconciliation_required": "warning",
    "open": "warning",
    "medium": "warning",
    "under_review": "accent",
    "pending_approval": "accent",
    "awaiting_human_approval": "accent",
    "assigned": "accent",
    "investigating": "accent",
    "unhealthy": "danger",
    "failed": "danger",
    "rejected": "danger",
    "escalated": "danger",
    "escalated_to_finance": "danger",
    "high": "danger",
    "false": "danger",
    "down": "danger",
}


def apply_dashboard_styles() -> None:
    """Apply a refined Linear/Vercel/Stripe-inspired dark SaaS theme and responsive layout."""
    st.markdown(
        """
        <style>
        :root {
            --vira-bg: #09090b;
            --vira-sidebar-bg: #0d0e12;
            --vira-surface: #111217;
            --vira-surface-elevated: #171921;
            --vira-border: rgba(255, 255, 255, 0.08);
            --vira-border-strong: rgba(255, 255, 255, 0.16);
            --vira-text: #fafafa;
            --vira-text-secondary: #a1a1aa;
            --vira-text-muted: #71717a;
            --vira-accent: #6366f1;
            --vira-accent-hover: #4f46e5;
            --vira-accent-soft: rgba(99, 102, 241, 0.14);
            --vira-success: #10b981;
            --vira-success-soft: rgba(16, 185, 129, 0.13);
            --vira-warning: #f59e0b;
            --vira-warning-soft: rgba(245, 158, 11, 0.13);
            --vira-danger: #f43f5e;
            --vira-danger-soft: rgba(244, 63, 94, 0.13);
            --vira-radius: 10px;
            --vira-transition: all 0.16s cubic-bezier(0.16, 1, 0.3, 1);
        }

        /* Base dark canvas & typography */
        html, body, [data-testid="stAppViewContainer"], .stApp {
            background-color: var(--vira-bg) !important;
            color: var(--vira-text) !important;
            font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
            -webkit-font-smoothing: antialiased;
        }

        [data-testid="stHeader"] {
            background-color: rgba(9, 9, 11, 0.85) !important;
            border-bottom: 1px solid var(--vira-border);
        }

        [data-testid="stMainBlockContainer"], .block-container {
            max-width: 1260px;
            padding-top: 2.75rem !important;
            padding-bottom: 2.5rem !important;
        }

        [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlock"] {
            gap: 0.62rem !important;
        }

        h1, h2, h3, h4 {
            color: var(--vira-text) !important;
            letter-spacing: -0.02em;
            font-weight: 600 !important;
        }

        p, li, label, .stMarkdown {
            color: var(--vira-text);
        }

        [data-testid="stCaptionContainer"], .vira-muted {
            color: var(--vira-text-secondary) !important;
            font-size: 0.875rem;
        }

        code {
            font-family: "JetBrains Mono", "SFMono-Regular", Consolas, monospace !important;
            background-color: rgba(255, 255, 255, 0.06) !important;
            color: #e4e4e7 !important;
            border: 1px solid var(--vira-border);
            border-radius: 5px;
            padding: 0.1rem 0.35rem;
            font-size: 0.83em;
        }

        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background-color: var(--vira-sidebar-bg) !important;
            border-right: 1px solid var(--vira-border);
        }

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
            color: var(--vira-text-secondary);
        }

        /* Dividers */
        hr {
            border-color: var(--vira-border) !important;
            margin: 0.5rem 0 !important;
        }

        /* SaaS Cards & Header Blocks */
        .vira-card {
            background-color: var(--vira-surface);
            border: 1px solid var(--vira-border);
            border-radius: var(--vira-radius);
            padding: 0.9rem 1.15rem;
            margin-bottom: 0.65rem;
            transition: border-color 0.15s ease;
        }

        .vira-card:hover {
            border-color: var(--vira-border-strong);
        }

        .vira-surface-panel {
            background-color: var(--vira-surface-elevated);
            border: 1px solid var(--vira-border);
            border-radius: var(--vira-radius);
            padding: 0.85rem 1.1rem;
            margin-bottom: 0.6rem;
        }

        .vira-page-banner {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.65rem;
            padding: 0.75rem 1.1rem;
            margin-bottom: 0.75rem;
            background-color: var(--vira-surface);
            border: 1px solid var(--vira-border);
            border-radius: var(--vira-radius);
        }

        .vira-page-banner-sub {
            color: var(--vira-text-secondary);
            font-size: 0.88rem;
            margin-top: 0.15rem;
        }

        .vira-sidebar-brand {
            padding: 0.5rem 0.25rem 0.75rem 0.25rem;
            margin-bottom: 0.25rem;
        }

        .vira-sidebar-title {
            font-size: 1.08rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: var(--vira-text);
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }

        .vira-sidebar-sub {
            font-size: 0.78rem;
            color: var(--vira-text-muted);
            margin-top: 0.15rem;
        }

        .vira-sidebar-card {
            background-color: var(--vira-surface);
            border: 1px solid var(--vira-border);
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
            margin: 0.4rem 0 0.75rem 0;
        }

        .vira-role-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--vira-text-muted);
            margin-bottom: 0.25rem;
        }

        /* Status Pills */
        .vira-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.22rem 0.62rem;
            border-radius: 9999px;
            font-size: 0.78rem;
            font-weight: 500;
            border: 1px solid transparent;
            white-space: nowrap;
        }

        .vira-pill-neutral {
            background-color: rgba(255, 255, 255, 0.06);
            color: var(--vira-text-secondary);
            border-color: var(--vira-border);
        }

        .vira-pill-accent {
            background-color: var(--vira-accent-soft);
            color: #a5b4fc;
            border-color: rgba(99, 102, 241, 0.35);
        }

        .vira-pill-success {
            background-color: var(--vira-success-soft);
            color: #6ee7b7;
            border-color: rgba(16, 185, 129, 0.35);
        }

        .vira-pill-warning {
            background-color: var(--vira-warning-soft);
            color: #fcd34d;
            border-color: rgba(245, 158, 11, 0.35);
        }

        .vira-pill-danger {
            background-color: var(--vira-danger-soft);
            color: #fda4af;
            border-color: rgba(244, 63, 94, 0.35);
        }

        /* Workflow Progress Stepper */
        .vira-stepper {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.65rem;
            margin: 0.75rem 0 1rem 0;
        }

        .vira-step {
            background-color: var(--vira-surface);
            border: 1px solid var(--vira-border);
            border-radius: 8px;
            padding: 0.65rem 0.85rem;
            transition: var(--vira-transition);
        }

        .vira-step-done {
            border-color: rgba(16, 185, 129, 0.38);
            background-color: rgba(16, 185, 129, 0.07);
        }

        .vira-step-active {
            border-color: rgba(99, 102, 241, 0.5);
            background-color: rgba(99, 102, 241, 0.1);
        }

        .vira-step-warn {
            border-color: rgba(245, 158, 11, 0.45);
            background-color: rgba(245, 158, 11, 0.08);
        }

        .vira-step-error {
            border-color: rgba(244, 63, 94, 0.45);
            background-color: rgba(244, 63, 94, 0.08);
        }

        .vira-step-idx {
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--vira-text-muted);
        }

        .vira-step-title {
            font-size: 0.86rem;
            font-weight: 600;
            color: var(--vira-text);
            margin-top: 0.12rem;
        }

        .vira-step-state {
            font-size: 0.76rem;
            color: var(--vira-text-secondary);
            margin-top: 0.15rem;
        }

        /* Key-Value Metadata Grid */
        .vira-kv-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
            gap: 0.55rem 0.75rem;
            background-color: var(--vira-surface);
            border: 1px solid var(--vira-border);
            border-radius: var(--vira-radius);
            padding: 0.75rem 1rem;
            margin: 0.45rem 0 0.7rem 0;
        }

        .vira-kv-label {
            font-size: 0.73rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--vira-text-muted);
            margin-bottom: 0.2rem;
        }

        .vira-kv-val {
            font-size: 0.9rem;
            font-weight: 500;
            color: var(--vira-text);
            word-break: break-word;
        }

        /* Streamlit Metrics */
        [data-testid="stMetric"] {
            background-color: var(--vira-surface) !important;
            border: 1px solid var(--vira-border) !important;
            border-radius: var(--vira-radius) !important;
            padding: 0.68rem 0.95rem !important;
            transition: border-color 0.15s ease;
        }

        [data-testid="stMetric"]:hover {
            border-color: var(--vira-border-strong) !important;
        }

        [data-testid="stMetricLabel"] {
            color: var(--vira-text-secondary) !important;
            font-size: 0.8rem !important;
        }

        [data-testid="stMetricValue"] {
            color: var(--vira-text) !important;
            font-weight: 600 !important;
            letter-spacing: -0.02em;
        }

        /* Forms & Expanders */
        [data-testid="stForm"] {
            background-color: var(--vira-surface) !important;
            border: 1px solid var(--vira-border) !important;
            border-radius: var(--vira-radius) !important;
            padding: 0.95rem 1.1rem !important;
        }

        [data-testid="stExpander"] {
            background-color: var(--vira-surface) !important;
            border: 1px solid var(--vira-border) !important;
            border-radius: var(--vira-radius) !important;
        }

        /* Inputs, Textareas, Selectboxes, Number Stepper Buttons, Popovers */
        [data-testid="stTextInput"] input,
        [data-testid="stNumberInput"] input,
        [data-testid="stTextArea"] textarea,
        [data-baseweb="select"] > div {
            background-color: #0b0c10 !important;
            color: var(--vira-text) !important;
            border: 1px solid var(--vira-border) !important;
            border-radius: 8px !important;
        }

        [data-testid="stNumberInput"] button {
            background-color: var(--vira-surface-elevated) !important;
            color: var(--vira-text) !important;
            border: 1px solid var(--vira-border) !important;
        }

        [data-testid="stNumberInput"] button:hover {
            background-color: #232634 !important;
            border-color: var(--vira-border-strong) !important;
        }

        [data-baseweb="popover"],
        [data-baseweb="menu"],
        [role="listbox"] {
            background-color: var(--vira-surface) !important;
            color: var(--vira-text) !important;
            border: 1px solid var(--vira-border-strong) !important;
        }

        [role="option"] {
            color: var(--vira-text) !important;
            background-color: transparent !important;
        }

        [role="option"]:hover,
        [role="option"][aria-selected="true"] {
            background-color: var(--vira-surface-elevated) !important;
        }

        [data-testid="stTextInput"] input:focus,
        [data-testid="stNumberInput"] input:focus,
        [data-testid="stTextArea"] textarea:focus,
        [data-baseweb="select"] > div:focus-within {
            border-color: var(--vira-accent) !important;
            box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.22) !important;
        }

        /* High-contrast Dark Alerts & Notifications */
        [data-testid="stAlert"],
        [data-testid="stAlertContainer"],
        div[role="alert"] {
            background-color: var(--vira-surface-elevated) !important;
            color: var(--vira-text) !important;
            border: 1px solid var(--vira-border-strong) !important;
            border-radius: 8px !important;
        }

        [data-testid="stAlert"] p,
        [data-testid="stAlert"] span,
        [data-testid="stAlertContainer"] p,
        div[role="alert"] p {
            color: var(--vira-text) !important;
        }

        /* Buttons (primary, primaryFormSubmit, secondary, link buttons) */
        .stButton > button,
        [data-testid="stFormSubmitButton"] > button,
        [data-testid="stLinkButton"] > a {
            border-radius: 8px !important;
            font-weight: 500 !important;
            transition: background-color 0.15s ease, border-color 0.15s ease !important;
            border: 1px solid var(--vira-border-strong) !important;
        }

        button[kind="primary"],
        button[kind="primaryFormSubmit"],
        [data-testid="stBaseButton-primary"],
        [data-testid="stBaseButton-primaryFormSubmit"],
        [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"],
        [data-testid="stLinkButton"] > a[kind="primary"] {
            background-color: var(--vira-accent) !important;
            border-color: var(--vira-accent) !important;
            color: #ffffff !important;
        }

        button[kind="primary"]:hover,
        button[kind="primaryFormSubmit"]:hover,
        [data-testid="stBaseButton-primary"]:hover,
        [data-testid="stBaseButton-primaryFormSubmit"]:hover,
        [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"]:hover,
        [data-testid="stLinkButton"] > a[kind="primary"]:hover {
            background-color: var(--vira-accent-hover) !important;
            border-color: var(--vira-accent-hover) !important;
        }

        button[kind="secondary"],
        button[kind="secondaryFormSubmit"],
        [data-testid="stBaseButton-secondary"],
        [data-testid="stBaseButton-secondaryFormSubmit"] {
            background-color: var(--vira-surface-elevated) !important;
            color: var(--vira-text) !important;
        }

        button[kind="secondary"]:hover,
        button[kind="secondaryFormSubmit"]:hover,
        [data-testid="stBaseButton-secondary"]:hover,
        [data-testid="stBaseButton-secondaryFormSubmit"]:hover {
            border-color: rgba(255, 255, 255, 0.28) !important;
            background-color: #1f222c !important;
        }

        /* Tabs */
        [data-baseweb="tab-list"] {
            gap: 0.35rem;
            border-bottom: 1px solid var(--vira-border) !important;
            padding-bottom: 0.25rem;
        }

        [data-baseweb="tab"] {
            background-color: transparent !important;
            color: var(--vira-text-secondary) !important;
            border: 1px solid transparent !important;
            border-radius: 7px !important;
            padding: 0.45rem 0.9rem !important;
            font-weight: 500 !important;
            transition: background-color 0.12s ease, color 0.12s ease;
        }

        [data-baseweb="tab"]:hover {
            color: var(--vira-text) !important;
            background-color: rgba(255, 255, 255, 0.04) !important;
        }

        [data-baseweb="tab"][aria-selected="true"] {
            color: var(--vira-text) !important;
            background-color: var(--vira-surface-elevated) !important;
            border: 1px solid var(--vira-border) !important;
        }

        /* File Uploader & DataFrames */
        [data-testid="stFileUploader"] section {
            background-color: #0b0c10 !important;
            border: 1px dashed var(--vira-border-strong) !important;
            border-radius: var(--vira-radius) !important;
        }

        [data-testid="stDataFrame"] {
            border: 1px solid var(--vira-border);
            border-radius: var(--vira-radius);
            overflow: hidden;
        }

        /* Responsive breakpoints (tablet & mobile) */
        @media (max-width: 1024px) {
            [data-testid="stMainBlockContainer"], .block-container {
                padding-left: 1.25rem !important;
                padding-right: 1.25rem !important;
            }
            .vira-stepper {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        @media (max-width: 768px) {
            [data-testid="stMainBlockContainer"], .block-container {
                padding-top: 1.25rem !important;
                padding-left: 0.85rem !important;
                padding-right: 0.85rem !important;
            }
            .vira-stepper {
                grid-template-columns: 1fr;
            }
            .vira-page-banner {
                padding: 0.85rem 1rem;
            }
            [data-testid="stForm"] {
                padding: 1rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_login_styles() -> None:
    """Apply dark navy/indigo fintech gradient styling and responsive split layout for login."""
    st.markdown(
        """
        <style>
        /* Hide sidebar & developer Deploy toolbar on public authentication view */
        [data-testid="stSidebar"],
        [data-testid="collapsedControl"],
        [data-testid="stToolbar"] {
            display: none !important;
        }

        [data-testid="stHeader"] {
            background: transparent !important;
            border-bottom: none !important;
        }

        /* Rich dark navy/indigo canvas with electric blue, purple & cyan radial accents */
        html, body, [data-testid="stAppViewContainer"], .stApp {
            background-color: #050816 !important;
            background-image:
                radial-gradient(ellipse 68% 55% at 14% 18%, rgba(59, 130, 246, 0.22), transparent 62%),
                radial-gradient(ellipse 60% 52% at 86% 22%, rgba(139, 92, 246, 0.20), transparent 60%),
                radial-gradient(ellipse 50% 45% at 48% 92%, rgba(6, 182, 212, 0.13), transparent 65%),
                linear-gradient(160deg, #050816 0%, #0b1129 52%, #110d2e 100%) !important;
        }

        [data-testid="stMainBlockContainer"], .block-container {
            max-width: 1120px !important;
            padding-top: 3.25rem !important;
            padding-bottom: 3rem !important;
        }

        /* Left Hero Column */
        .vira-login-hero {
            padding: 1.25rem 1.25rem 1rem 0.25rem;
        }

        .vira-brand-lockup {
            display: inline-flex;
            align-items: center;
            gap: 0.72rem;
            margin-bottom: 1.5rem;
        }

        .vira-shield-badge {
            width: 44px;
            height: 44px;
            border-radius: 12px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.28), rgba(139, 92, 246, 0.30));
            border: 1px solid rgba(99, 102, 241, 0.45);
            box-shadow: 0 8px 24px rgba(59, 130, 246, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.16);
        }

        .vira-brand-name {
            font-size: 1.22rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            color: #f8fafc;
            line-height: 1.15;
        }

        .vira-brand-tag {
            font-size: 0.76rem;
            font-weight: 500;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #67e8f9;
        }

        .vira-hero-title {
            font-size: clamp(2rem, 3.2vw, 2.75rem);
            font-weight: 700;
            line-height: 1.12;
            letter-spacing: -0.035em;
            margin: 0 0 0.85rem 0;
            background: linear-gradient(135deg, #ffffff 0%, #c7d2fe 55%, #67e8f9 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .vira-hero-sub {
            font-size: 1.02rem;
            line-height: 1.55;
            color: #cbd5e1;
            max-width: 30rem;
            margin: 0 0 1.65rem 0;
        }

        .vira-hero-visual {
            position: relative;
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            background: linear-gradient(145deg, rgba(15, 23, 52, 0.82), rgba(20, 24, 58, 0.62));
            border: 1px solid rgba(129, 140, 248, 0.24);
            box-shadow: 0 20px 48px rgba(3, 7, 24, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.08);
            overflow: hidden;
        }

        .vira-hero-flow {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.7rem;
            margin-top: 0.9rem;
        }

        .vira-flow-node {
            background: rgba(10, 15, 38, 0.72);
            border: 1px solid rgba(99, 102, 241, 0.24);
            border-radius: 11px;
            padding: 0.72rem 0.75rem;
            transition: border-color 0.18s ease, transform 0.18s ease;
        }

        .vira-flow-node:hover {
            border-color: rgba(56, 189, 248, 0.45);
            transform: translateY(-2px);
        }

        .vira-flow-dot {
            width: 8px;
            height: 8px;
            border-radius: 9999px;
            margin-bottom: 0.45rem;
        }

        .vira-flow-label {
            font-size: 0.8rem;
            font-weight: 600;
            color: #f1f5f9;
            margin-bottom: 0.15rem;
        }

        .vira-flow-caption {
            font-size: 0.72rem;
            color: #94a3b8;
        }

        /* Right Auth Card container (Streamlit st.container(border=True)) */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(155deg, rgba(16, 22, 52, 0.90), rgba(14, 18, 42, 0.94)) !important;
            border: 1px solid rgba(99, 102, 241, 0.34) !important;
            border-radius: 18px !important;
            padding: 1.75rem 1.65rem 1.55rem 1.65rem !important;
            box-shadow:
                0 24px 60px rgba(2, 6, 23, 0.68),
                0 0 0 1px rgba(56, 189, 248, 0.08),
                inset 0 1px 0 rgba(255, 255, 255, 0.09) !important;
            backdrop-filter: blur(16px);
        }

        .vira-auth-header {
            margin-bottom: 1.15rem;
        }

        .vira-auth-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.38rem;
            padding: 0.24rem 0.65rem;
            border-radius: 9999px;
            font-size: 0.74rem;
            font-weight: 600;
            color: #67e8f9;
            background: rgba(6, 182, 212, 0.12);
            border: 1px solid rgba(6, 182, 212, 0.30);
            margin-bottom: 0.85rem;
        }

        .vira-auth-title {
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.03em;
            color: #ffffff;
            margin: 0 0 0.28rem 0;
        }

        .vira-auth-sub {
            font-size: 0.95rem;
            color: #a5b4fc;
            margin: 0;
        }

        /* Vibrant gradient primary buttons on login page */
        .stLinkButton > a[kind="primary"],
        [data-testid="stLinkButton"] > a[kind="primary"],
        button[kind="primaryFormSubmit"],
        [data-testid="stBaseButton-primaryFormSubmit"],
        [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"] {
            background: linear-gradient(135deg, #3b82f6 0%, #6366f1 55%, #8b5cf6 100%) !important;
            border: 1px solid rgba(165, 180, 252, 0.38) !important;
            border-radius: 10px !important;
            color: #ffffff !important;
            font-weight: 600 !important;
            min-height: 2.75rem !important;
            box-shadow: 0 10px 26px rgba(79, 70, 229, 0.38) !important;
            transition: transform 0.16s ease, box-shadow 0.16s ease, filter 0.16s ease !important;
        }

        .stLinkButton > a[kind="primary"]:hover,
        [data-testid="stLinkButton"] > a[kind="primary"]:hover,
        button[kind="primaryFormSubmit"]:hover,
        [data-testid="stBaseButton-primaryFormSubmit"]:hover,
        [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"]:hover {
            transform: translateY(-1px) !important;
            filter: brightness(1.07) !important;
            box-shadow: 0 14px 32px rgba(99, 102, 241, 0.5) !important;
        }

        /* Keep dev form seamless inside right auth card */
        [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stForm"] {
            background: transparent !important;
            border: none !important;
            padding: 0.25rem 0 0 0 !important;
        }

        [data-testid="stTextInput"] input {
            background-color: rgba(7, 11, 28, 0.85) !important;
            border: 1px solid rgba(129, 140, 248, 0.28) !important;
            border-radius: 10px !important;
        }

        [data-testid="stTextInput"] input:focus {
            border-color: #38bdf8 !important;
            box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.22) !important;
        }

        /* Responsive tablet & mobile adjustments */
        @media (max-width: 1024px) {
            [data-testid="stMainBlockContainer"], .block-container {
                padding-top: 2rem !important;
                padding-left: 1.5rem !important;
                padding-right: 1.5rem !important;
            }
            .vira-login-hero {
                padding: 0.5rem 0 0.75rem 0;
            }
        }

        @media (max-width: 768px) {
            [data-testid="stMainBlockContainer"], .block-container {
                padding-top: 1rem !important;
                padding-left: 1rem !important;
                padding-right: 1rem !important;
            }
            .vira-brand-lockup {
                margin-bottom: 0.85rem;
            }
            .vira-hero-sub {
                margin-bottom: 1rem;
                font-size: 0.94rem;
            }
            .vira-hero-visual {
                padding: 0.75rem 0.85rem;
            }
            .vira-hero-flow {
                display: none;
            }
            [data-testid="stVerticalBlockBorderWrapper"] {
                padding: 1.25rem 1.1rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_status_badge(status_value: str | None) -> str:
    if not status_value:
        return "⚪ Unknown"
    key = status_value.strip().lower()
    icon, label = _STATUS_BADGE_MAP.get(key, ("⚪", status_value.replace("_", " ").title()))
    return f"{icon} {label}"


def render_status_pill(status_value: str | None, *, prefix: str | None = None) -> str:
    """Return escaped HTML for a refined SaaS pill badge."""
    raw = (status_value or "unknown").strip()
    key = raw.lower()
    tone = _STATUS_TONE_MAP.get(key, "neutral")
    badge_text = format_status_badge(status_value)
    label_html = (
        f"{html.escape(prefix)}: {html.escape(badge_text)}"
        if prefix
        else html.escape(badge_text)
    )
    return f'<span class="vira-pill vira-pill-{tone}">{label_html}</span>'


def render_page_banner(subtitle: str, *, pill_text: str | None = None, pill_tone: str = "accent") -> None:
    """Render a clean SaaS subheader banner with an optional right-aligned status pill."""
    pill_html = (
        f'<span class="vira-pill vira-pill-{html.escape(pill_tone)}">{html.escape(pill_text)}</span>'
        if pill_text
        else ""
    )
    st.markdown(
        f"""
        <div class="vira-page-banner">
            <div>
                <div class="vira-page-banner-sub">{html.escape(subtitle)}</div>
            </div>
            <div>{pill_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_key_value_grid(items: list[tuple[str, Any]]) -> None:
    """Render structured key-value metadata inside a responsive SaaS card grid."""
    cells: list[str] = []
    for label, val in items:
        display = "—" if val is None or val == "" else str(val)
        cells.append(
            f'<div><div class="vira-kv-label">{html.escape(label)}</div>'
            f'<div class="vira-kv-val">{html.escape(display)}</div></div>'
        )
    st.markdown(
        f'<div class="vira-kv-grid">{"".join(cells)}</div>',
        unsafe_allow_html=True,
    )


def render_step_progress(steps: list[tuple[str, str, str]]) -> None:
    """Render a 4-stage horizontal workflow progress indicator.

    Each item is ``(step_title, status_caption, visual_state)`` where ``visual_state``
    is one of ``done``, ``active``, ``warn``, ``error``, ``pending``.
    """
    allowed = {"done", "active", "warn", "error", "pending"}
    cards: list[str] = []
    for idx, (title, caption, vstate) in enumerate(steps, start=1):
        cls = f"vira-step vira-step-{vstate}" if vstate in allowed else "vira-step"
        cards.append(
            f'<div class="{cls}">'
            f'<div class="vira-step-idx">Step {idx}</div>'
            f'<div class="vira-step-title">{html.escape(title)}</div>'
            f'<div class="vira-step-state">{html.escape(caption)}</div>'
            f"</div>"
        )
    st.markdown(f'<div class="vira-stepper">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_api_error(exc: ViraAPIError) -> None:
    """Render a structured API error cleanly without exposing raw tokens or stack traces."""
    st.error(f"**{exc.error_code}:** {exc.message}")
    if exc.details:
        with st.expander("Validation / Error Details", expanded=False):
            for item in exc.details:
                st.write(f"- {item}")


_ALLOWED_FLASH_LEVELS = frozenset({"success", "info", "warning", "error"})


def set_flash_feedback(level: str, message: str, *, scope: str = "global") -> None:
    """Queue a one-shot status banner to display cleanly after `st.rerun()`."""
    norm_level = level.strip().lower()
    if norm_level not in _ALLOWED_FLASH_LEVELS:
        norm_level = "info"
    store = dict(st.session_state.get("_vira_flash_feedback") or {})
    store[scope] = (norm_level, str(message))
    st.session_state["_vira_flash_feedback"] = store


def render_flash_feedback(*, scope: str = "global") -> None:
    """Render and consume any queued one-shot status banner for `scope`."""
    store = dict(st.session_state.get("_vira_flash_feedback") or {})
    entry = store.pop(scope, None)
    if entry is None:
        return
    st.session_state["_vira_flash_feedback"] = store
    level, message = entry
    fn = getattr(st, level if level in _ALLOWED_FLASH_LEVELS else "info", None)
    if callable(fn):
        fn(message)


def is_action_busy(action_key: str) -> bool:
    """Return True while `action_key` has an in-flight API submission."""
    return bool(st.session_state.get(f"_vira_busy_{action_key}"))


def get_action_key(action_key: str) -> str:
    """Return the active generation-scoped widget key for a slot-rendered button."""
    gen = int(st.session_state.get(f"_vira_gen_{action_key}", 0))
    return f"{action_key}_g{gen}"


def bump_action_generation(action_key: str) -> int:
    """Advance and return the generation counter for a slot-rendered button."""
    gen_key = f"_vira_gen_{action_key}"
    next_gen = int(st.session_state.get(gen_key, 0)) + 1
    st.session_state[gen_key] = next_gen
    return next_gen


def try_begin_action(action_key: str) -> bool:
    """Atomically claim an in-flight lock so concurrent/duplicate clicks cannot double-submit."""
    if is_action_busy(action_key):
        return False
    st.session_state[f"_vira_busy_{action_key}"] = True
    return True


def finish_ui_action(action_key: str) -> None:
    """Release an in-flight action lock after execution completes or fails."""
    st.session_state[f"_vira_busy_{action_key}"] = False


def set_action_result(result_key: str, value: Any) -> None:
    """Persist structured action outcome across `st.rerun()`."""
    st.session_state[f"_vira_result_{result_key}"] = value


def get_action_result(result_key: str, default: Any = None) -> Any:
    """Retrieve persisted action outcome if present."""
    return st.session_state.get(f"_vira_result_{result_key}", default)


def pop_action_result(result_key: str, default: Any = None) -> Any:
    """Retrieve and clear persisted one-shot action outcome."""
    return st.session_state.pop(f"_vira_result_{result_key}", default)


def render_backend_health_banner(client: ViraAPIClient) -> dict[str, Any] | None:
    """Fetch GET /health safely for the sidebar status card."""
    try:
        health = client.health()
        status_val = str(health.get("status", "unknown"))
        st.sidebar.markdown(f"**API Status:** {format_status_badge(status_val)}")
        st.sidebar.caption(
            f"DB: {'OK' if health.get('db_ok') else 'Down'} | "
            f"Chroma: {health.get('chroma_chunks', 0)} chunks | "
            f"Checkpointer: `{health.get('checkpointer_type', 'unknown')}`"
        )
        return health
    except ViraAPIError as exc:
        st.sidebar.markdown("**API Status:** 🔴 Unavailable")
        st.sidebar.caption(f"{exc.error_code}: {exc.message}")
        return None
