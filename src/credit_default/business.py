"""Step 7: business layer. YOURS TO WRITE.

Run:  uv run python -m credit_default.business

AUC is not money. This step answers the question a credit manager asks: if
we approved loans using this model instead of Lending Club's grades, would we
have lost less and earned more?

Data
----
data.load_outcomes("val") gives realised cash flows per loan, joined on id:
funded_amnt, total_pymnt, total_rec_prncp, total_rec_int, total_rec_late_fee,
recoveries, collection_recovery_fee. These are leakage as features. Use them
ONLY to score policies after the fact, never as model inputs.

Spec
----
1. Verify before using. Check on val whether
       total_pymnt ~= total_rec_prncp + total_rec_int + total_rec_late_fee + recoveries
   (i.e. whether recoveries are already inside total_pymnt). The answer
   decides the profit formula. Print the max and median absolute gap.
2. Net profit per loan, in dollars:
       net = total_pymnt - funded_amnt - collection_recovery_fee
   (adjust if step 1 shows recoveries are not in total_pymnt). Sanity check:
   mean net for Fully Paid should be positive, for Charged Off negative.
3. Score val with both models and apply each model's saved calibrator
   (calibrate.apply_calibrator) so PDs are on the calibrated scale.
4. Policies, each swept over approval rates from 10% to 100%:
     grade:       approve best sub_grades first (A1, A2, ..., G5)
     baseline:    approve lowest calibrated PD first
     challenger:  same
   For each policy and approval rate: loans approved, default rate among
   approved, total net profit, profit per dollar lent.
5. Plot reports/business_val.png with two panels against approval rate:
   total net profit, and default rate. One line per policy.
6. Headline comparison at matched volume: take the approval rate of
   "approve grades A to C" and report each policy's default rate and profit
   at that same approval rate. Matching volume is what makes the comparison
   fair. Save to reports/business_val.json.
7. Choose a cutoff for the challenger: the calibrated PD threshold that
   maximises total net profit on val. Save it to reports/business_val.json.
   Step 9 applies this exact threshold to test, without re-tuning.

Things to decide and be able to defend
--------------------------------------
- Selection bias. Every loan here was already approved by Lending Club. The
  model has never seen anyone they rejected, so "approve 100%" means "approve
  everyone LC approved", not everyone who applied. Fixing this needs reject
  inference, which is out of scope. Say so plainly.
- Pricing is fixed. Interest rates were set by LC grade. Declining a risky
  loan in a high grade also gives up that grade's interest. The model picks
  loans, it does not reprice them.
- What the profit figure leaves out: time value of money, funding cost, LC's
  1% servicing fee. State which you include. Profit per dollar lent over a
  3-year loan is not an annual return.
- The cutoff is chosen on val (2014). Test (2015) has a higher default rate,
  so the val-optimal cutoff will probably be too loose on test. Report what
  happens rather than re-tuning.

Optional, strong extension: a price-aware policy. int_rate is a benchmark
column, not a model feature, so the business layer may use it. Approve a loan
when expected profit is positive:
    expected profit ~= (1 - PD) * interest earned - PD * loss given default
with loss given default estimated from val charge-offs. This is how a lender
actually uses a PD, and it is the most interesting result if it beats a plain
PD cutoff.
"""

from __future__ import annotations

from . import config as cfg  # noqa: F401
from . import data, metrics  # noqa: F401


def main() -> None:
    raise NotImplementedError("Write the business layer. Spec is in the module docstring.")


if __name__ == "__main__":
    main()
