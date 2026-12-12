/* Worked examples: formula first, hints only; the full solution appears after a correct answer, two wrong tries or all hints. */
(function(){
const F={
wEUR:`⟦q(t)=\\dfrac{q_i}{(1+bD_it)^{1/b}}⟧;  ⟦t_{life}=\\dfrac{(q_i/q_{el})^b-1}{bD_i}⟧;  ⟦N_p=\\dfrac{365.25\\,q_i^{\\,b}}{(1-b)D_i}\\left[q_i^{\\,1-b}-q_{el}^{\\,1-b}\\right]⟧ with rates in bbl/D and ⟦D_i⟧ in 1/year.`,
wBar:`⟦P_{all}=(1-\\beta)\\prod_kp_k+\\beta\\min_kp_k⟧;  ⟦\\text{events/yr}=fP_{all}⟧;  ⟦\\text{expected loss}=fP_{all}C⟧.`,
wRatio:`⟦L=fP_{all}C⟧;  ⟦\\text{avoided}=N(L_{now}-L_{new})⟧;  ⟦\\text{ratio}=\\text{avoided}/\\text{cost}⟧.`
};
const H={
wEUR:[`Concept: the exponent b controls how slowly the late-time rate falls, so a larger b gives a longer tail and more oil. Moving the initial rate, the decline and the exponent together compounds the effect.`,`Formula check: raise each rate to the power b, and to the power 1 − b, before you combine them. Rates are in bbl/D and decline in 1 per year. The 365.25 converts days to years. Divide by 1,000 for Mbbl.`,`Similar problem: 500 bbl/D, 1.0 per year, b = 0.5 and a limit of 10 bbl/D give a life of 12.1 years and 314 Mbbl. Use the same steps with the numbers above for each case.`],
wBar:[`Concept: if failures were independent the chance that all barriers fail would be the product. A share of failures with a common cause is defeated together, and that share is as likely as the weakest barrier to fail.`,`Formula check: weight the product by 1 − β and the smallest chance by β, then add them. Events per year is the demand rate times that chance. The loss is in $ million per year.`,`Similar problem: three barriers at 0.1 each and β = 0.10 give 0.9 × 0.001 + 0.1 × 0.1 = 0.0109. With a demand of 1 per year and a $100 million event, the loss is 1.09 $ million per year. Use the same steps with the numbers above.`],
wRatio:[`Concept: a new barrier lowers the expected loss, but the common-cause term does not shrink with an extra barrier of the same kind. The benefit is the fall in expected loss over the operating life.`,`Formula check: find the chance with four barriers, the new expected loss per year, and the fall from the old one. Multiply the fall by the years. Divide by the cost. All money is in $ million.`,`Similar problem: a loss that falls from 0.50 to 0.30 $ million per year over 10 years avoids 2.0 $ million. At a cost of 1.6 $ million the ratio is 1.25. Use the same steps with the numbers above.`]
};
for(const id of Object.keys(WK)){
  const w=WK[id];
  w.sol=w.steps.map(s=>'<p>'+s+'</p>').join('');
  w.steps=H[id]||[];w.formula=F[id]||'';
  if(!H[id]||!F[id])console.error('worked rules missing',id);
}
})();
