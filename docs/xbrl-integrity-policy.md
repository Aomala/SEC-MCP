# Financial fact classification and release policy

This change follows the November 26, 2026 Fineas audit. It addresses context selection, currency conversion, unsafe total/subtotal substitutions, and stale numerical caches. It does not establish that every issuer, metric or future filing is correct.

## What counts as the same fact

A candidate must identify the legal issuer (CIK), filing accession, taxonomy concept, reporting currency/unit, period end, duration or instant, and consolidated/dimensional scope. A concept label or ticker is insufficient. Annual, year-to-date, standalone-quarter and transaction-period values are different observations even when their end dates agree.

Resolve the requested filing and financial statement period first. Then select eligible facts and apply a metric definition. Aggregate components only when their contexts agree. Conflicting duplicates, missing current facts and unresolved currency stay unavailable with a reason; do not reuse a prior-year amount or choose the largest number. An absent fact is not a reported zero.

The implementation retains an accession-scoped registry of reviewed currency/concept metadata with filing URLs. It contains no expected numerical answers. Policies require the exact CIK and accession; they do not transfer to another issuer or future filing. This is a bounded fallback while broader statement-role and linkbase evidence is developed.

Currency selection uses declared reviewed metadata where available. Otherwise, if the filing has multiple monetary units, it requires a unique currency shared by current financial-statement anchors across at least two statement families. Two currencies independently supported across statement families remain ambiguous, even when one convenience column has fewer tags. Foreign-currency option prices, acquisition notes, previous-year facts and physical units cannot outvote the primary statements.

Reviewed concept labels retain material scope differences. For example, Chevron's selected headline is explicitly **Total Revenues and Other Income**; it cannot feed an automatic operating gross-profit calculation. Walmart's selected total includes membership and other income. These labels are part of the evidence needed for peer comparisons.

## Industry definitions and peer checks

Industry classification chooses applicable definitions and diagnostics. It does not prove a candidate fact is correct, nor does peer similarity authorize replacing a reported amount.

| Company type | Definition distinctions to preserve | Checks to perform |
| --- | --- | --- |
| Operating companies | Consolidated revenue versus product/service totals, acquisition stubs and discontinued operations | Revenue less comparable cost of revenue reconciles to gross profit where those lines are reported; compare annual and quarter separately |
| Banks and brokers | Net interest income, noninterest income, gross interest revenue and net revenue are different measures; deposits are not automatically borrowing debt | Validate the issuer's reported net-revenue bridge; retain the definition of pretax/operating proxies |
| Insurers | Premiums, investment income, gains and total revenue are distinct; statutory measures differ from GAAP | Reconcile the reported revenue composition; do not substitute premiums for total revenue |
| REITs | Rental revenue, net income, FFO and AFFO have different definitions | Keep issuer-defined non-GAAP bridges separate; debt and cash must retain their reported scope |
| Foreign/IFRS filers | Presentation currency versus USD convenience translation; ordinary shares versus ADRs; annual versus semiannual reporting | Select native presentation facts first, convert monetary values once, never convert share counts or ratios |
| Companies with NCI or redeemable interests | Parent equity, consolidated equity and mezzanine/temporary equity are distinct | Reconcile assets against liabilities plus applicable equity classes; preserve reported values if an identity fails |

Within an industry, use at least two independently sourced issuers and different taxonomy/context patterns. Across industries, test each definition family. The frozen corpus includes the original 100-company inventory; detailed measured coverage and results belong in `financial-integrity-validation.md`. Sparse industries are not represented as thoroughly validated simply because another industry passes.

## Validation layers

1. **Context eligibility:** exact filing, period, duration, currency and scope. Reject conflicting duplicate facts rather than relying on row order. The current selector requires equal duplicate values; precision-aware acceptance of rounded duplicates remains future work.
2. **Statement evidence:** link the selected concept and any reviewed policy to the filing. Calculation and presentation relationships help distinguish totals from subtotals. A balanced calculation alone cannot prove semantic classification.
3. **Accounting diagnostics:** reconcile balance-sheet classes, comparable income-statement components and cash-flow periods. Never repair a disagreement by overwriting a reported liability or revenue figure.
4. **Independent numerical comparison:** compare like-for-like definitions, periods and currencies against filed statements. A secondary vendor disagreement is investigated, not resolved by majority vote. Vendor values can share an upstream source.
5. **Regression and invariance:** replay frozen filings through the production extraction path; shuffle rows, duplicate consistent observations, add unrelated facts and rename tickers without changing output. Changes in legal issuer identity must invalidate reviewed issuer-specific metadata.

Standalone quarters resolve directly reported three-month facts first, then use aligned same-fiscal-year cumulative subtraction where valid. Derived gross profit, margins and bank driver disclosures must use that final quarter basis too. A source-supplied gross profit remains distinct from a calculated gross profit. Missing predecessor history cannot leave a year-to-date amount labeled as a standalone quarter.

## Accuracy and completeness

Report these separately:

- Published-value accuracy: independently matching published observations / all independently checked published observations.
- Coverage: published observations / planned comparable observations.
- Correct of planned: matching observations / planned comparable observations.
- Known-error disposition: corrected numerically, withheld, still incorrect, or reference unavailable.

The original audit used a tolerance of the greater of one native currency unit and 0.1% of the reference amount. Passing that threshold is not exact equality. Precision-aware comparison based on filing rounding and strict-exact results should be shown separately whenever available. No sample establishes universal 100% accuracy.

Do not mark unavailable values as correct. Do not silently shrink denominators when a definition is difficult. Distinguish the 2,000 initially planned audit checks from the 1,294 that had comparable source evidence. The replay's coverage denominator is the latter.

## Cache and release boundary

`extraction_version.py` defines an internal numerical cache namespace. Disk financials and the relevant shared financial/segment cache types use the new version. Old records remain intact and must not be used as fallback for corrected numerical extraction. Source documents and narrative caches are unaffected.

Before production rollout: review the complete replay scorecard and remaining errors, measure cold-cache performance, warm a bounded representative set, and verify the consumer paths return the intended period and units. A bulk backfill is a separate approved operation. Rollback means reverting the code/version together, with the explicit understanding that the old version contains known extraction errors.

## Sources

- [SEC EDGAR XBRL Guide, June 2026](https://www.sec.gov/files/edgar/filer-information/specifications/xbrl-guide-2026-06-29.pdf)
- [XBRL International: Handling duplicate facts](https://www.xbrl.org/WGN/xbrl-duplicates/WGN-2025-01-14/xbrl-duplicates-2025-01-14.html)
- [XBRL International: Adopting Calculations 1.1](https://www.xbrl.org/guidance/adopting-calc1-1/)
