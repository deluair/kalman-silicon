* Reproducible StataNow SE oracle for Commerce-Department-style 4-indicator
* Dynamic Factor Model on real FRED coincident indicators (1967-02 .. 2026-10).
* Run from repository root: stata-se -b do baselines/stata/verify_dfactor.do

clear all
set more off

import delimited "data/coincident_panel.csv", clear asdouble
drop if missing(z_indpro) | missing(z_payems) | missing(z_rpi) | missing(z_cmrmtspl)
gen t = _n
tsset t

timer clear 1
timer on 1
dfactor (z_indpro z_payems z_rpi z_cmrmtspl = , noconstant ar(1)) (f = , ar(1/2)), difficult technique(bfgs) iterate(200)
timer off 1
timer list 1

display "LL_EXACT=" %24.16f e(ll)
display "N_OBS=" e(N)
matrix b = e(b)
local cols = colsof(b)
forvalues j = 1/`cols' {
    display "B_" `j' "=" %24.16f b[1,`j']
}

predict double f_filt, factor smethod(filter)
predict double f_smooth, factor smethod(smooth)
format f_filt f_smooth %22.15g
export delimited t date f_filt f_smooth using "baselines/stata/stata_dfm_oracle.csv", replace
