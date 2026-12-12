/* ============ DERIVATIONS, GLOSSARY ============ */
DER.dLimit={title:`Where the economic limit comes from`,predict:`why does a larger net revenue interest or a higher price lower the economic limit rate?`,steps:[
 [`In one month a well producing ⟦q⟧ barrels earns revenue to the operator of ⟦P\\times NRI\\times(1-s)\\times q⟧, since the royalty owners take ⟦1-NRI⟧ of the oil and the severance tax ⟦s⟧ comes out of what remains.`,`The revenue per barrel is the price times the share the operator keeps.`],
 [`The fixed operating cost ⟦C_{op}⟧ is paid each month whatever the rate. The monthly net cash flow is ⟦q\\,P\\,NRI(1-s)-C_{op}⟧.`,`Net cash flow is revenue less cost.`],
 [`The well stops paying when the net cash flow reaches zero. Setting ⟦qP\\,NRI(1-s)=C_{op}⟧ gives ⟦q_{el}=\\dfrac{C_{op}}{P\\,NRI(1-s)}⟧.`,`Solve for ⟦q⟧.`],
 [`A higher price or interest raises the denominator, so each barrel covers more of the fixed cost and fewer barrels are needed. Variable costs per barrel can be subtracted from the revenue per barrel in the denominator.`,`Compare the units: dollars per month over dollars per barrel gives barrels per month.`]]};
DER.dWacc={title:`Unlevering and relevering beta`,predict:`why does the equity beta rise when a firm borrows more, even though its business is unchanged?`,steps:[
 [`Assets earn the same return whoever pays for them. The asset (unlevered) beta is the weighted average of the debt and equity betas: ⟦\\beta_U=\\dfrac EV\\beta_E+\\dfrac DV\\beta_D⟧ when interest tax shields are ignored.`,`Weight each claim by its share of value.`],
 [`If debt is nearly riskless, ⟦\\beta_D\\approx0⟧, and ⟦\\beta_U=\\dfrac EV\\beta_E⟧, so ⟦\\beta_E=\\beta_U\\left(1+\\dfrac DE\\right)⟧.`,`Use ⟦V/E=1+D/E⟧.`],
 [`The tax shield on interest lowers the effective cost of debt financing. Hamada's relation reflects it by scaling the leverage term with ⟦1-T_c⟧: ⟦\\beta_L=\\beta_U\\left[1+(1-T_c)\\dfrac DE\\right]⟧.`,`With ⟦T_c=0⟧ the previous step is recovered.`],
 [`Equity holders absorb the whole business risk plus the fixed claim of the debt. More debt makes the equity return more variable, so its beta rises. Unlevering a peer ⟦\\beta_L⟧ reverses the formula: ⟦\\beta_U=\\beta_L/[1+(1-T_c)D/E]⟧.`,`Peers with different leverage can then be averaged on a common basis.`]]};
const GLOSS=[
 ['Net cash flow (NCF)','Money received less money spent in a period, before or after tax as stated.'],
 ['Payout','Time at which the cumulative net cash flow first reaches zero, found by interpolation. Undiscounted and before tax unless stated.'],
 ['NTIR (profitability index)','Sum of positive cash flows divided by the investment. Does not discount.'],
 ['Economic limit','Rate at which monthly net revenue equals the cost that stops when the well stops.'],
 ['Net present value (NPV)','Sum of cash flows, each discounted from its own time at a stated rate. NPV10 uses 10 percent per year.'],
 ['Effective monthly rate','(1 + i)<sup>1/12</sup> − 1. Compounds to exactly i in twelve months.'],
 ['Mid-period discounting','Placing each cash flow half a period earlier than the end of the period.'],
 ['Price deck','The set of price and cost assumptions a company requires for its evaluations, often with an escalation and a cap.'],
 ['Real and nominal rate','A real rate excludes inflation and goes with constant-dollar cash flows. A nominal rate includes it.'],
 ['Internal rate of return (IRR)','Discount rate at which NPV is zero. Can have several values, or none.'],
 ['Present value ratio (PVR)','NPV divided by the initial outlay. Equal to the discounted profitability index minus 1.'],
 ['Growth rate of return (GRR)','Rate that would grow the discounted investment into the compounded positive cash flows over a horizon.'],
 ['Terminal value','Value at the end of a forecast of all later cash flows, often from a growing perpetuity.'],
 ['Incremental analysis','Comparing added value with added investment when moving from one alternative to the next.'],
 ['Cost oil and profit oil','In a production-sharing contract, the part of revenue that recovers costs and the part that is split by agreed shares.'],
 ['Government take','The government share of revenue (royalty, profit oil and taxes) as a fraction of the total.'],
 ['WACC','Market-weighted average of the after-tax cost of debt and the cost of equity.'],
 ['Beta','Sensitivity of an equity return to the market return. Levered beta includes the effect of debt, unlevered (asset) beta does not.'],
 ['Yield to maturity (YTM)','Discount rate that equates a bond price to the present value of its coupons and principal.']
];

const OUTCOMES=['Find a payout by interpolation, an NTIR and an economic limit, and say what each measure leaves out','Convert an annual rate to an effective monthly rate and explain why dividing by 12 is not equivalent','State the price basis of an economic result and match nominal or real rates to the dollars used','Rank projects by NPV, PVR, IRR and GRR, and say when each is the right measure','Build the monthly cash flow of a single well, with a decline switch, taxes and costs, and read its NPV and IRR','Use incremental analysis to choose well spacing and explain how the discount rate moves the answer','Size facilities for a gas field by comparing NPV, PVR and IRR across design rates','Compute a WACC from market weights and a levered beta, and trace one year of a production-sharing contract'];
