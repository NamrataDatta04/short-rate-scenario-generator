/*---------------------------------------------------------------------------
  short_rate_scenarios.sas
  SAS/IML port of the scenario engine: Vasicek and CIR paths with exact and
  Euler schemes, compared with the closed-form mean and variance at T = 1.

  The Python package (src/ratesim) is the reference implementation.
  Expected: Euler variance about 10-11% above theory with weekly steps; exact
  scheme within Monte Carlo error.
---------------------------------------------------------------------------*/
proc iml;
  call randseed(2026);
  N = 100000;  T = 1;  steps = 52;  dt = T / steps;

  /* ---------------- Vasicek: dr = a(b - r)dt + s dW ---------------- */
  a = 10; b = 0.06; s = 0.04; r0 = 0.05;
  rE = j(N, 1, r0);  rX = j(N, 1, r0);  z = j(N, 1);
  e = exp(-a*dt);
  do k = 1 to steps;
    call randgen(z, "Normal");
    rE = rE + a*(b - rE)*dt + s*sqrt(dt)*z;                       /* Euler */
    rX = b + (rX - b)*e + s*sqrt((1 - e##2)/(2*a))*z;             /* exact */
  end;
  m_th = b + (r0 - b)*exp(-a*T);
  v_th = s##2/(2*a) * (1 - exp(-2*a*T));
  vas = (mean(rE) || var(rE) || mean(rX) || var(rX) || m_th || v_th || var(rE)/v_th);
  print vas[colname={"Euler mean" "Euler var" "Exact mean" "Exact var" "Theory mean" "Theory var" "Euler/Theory"}
            format=12.8 label="Vasicek, T = 1"];

  /* ---------------- CIR: dr = a(b - r)dt + s sqrt(r) dW ------------ */
  a = 10; b = 0.05; s = 0.04; r0 = 0.06;
  rE = j(N, 1, r0);  rX = j(N, 1, r0);
  e  = exp(-a*dt);
  c  = s##2*(1 - e)/(4*a);
  df = 4*a*b/s##2;
  do k = 1 to steps;
    call randgen(z, "Normal");
    rp = rE <> 0;                                                 /* full truncation */
    rE = rE + a*(b - rp)*dt + s*sqrt(rp*dt)#z;
    /* exact: ncx2(df, nc) = chi-square(df - 1) + (Z + sqrt(nc))^2 */
    nc = rX*e/c;
    chi = j(N, 1);  call randgen(chi, "Chisquare", df - 1);   /* valid because df > 1 */
    call randgen(z, "Normal");
    rX = c # (chi + (z + sqrt(nc))##2);
  end;
  m_th = b + (r0 - b)*exp(-a*T);
  v_th = r0*s##2/a*(exp(-a*T) - exp(-2*a*T)) + b*s##2/(2*a)*(1 - exp(-a*T))##2;
  cir = (mean(rE) || var(rE) || mean(rX) || var(rX) || m_th || v_th || var(rE)/v_th);
  print cir[colname={"Euler mean" "Euler var" "Exact mean" "Exact var" "Theory mean" "Theory var" "Euler/Theory"}
            format=12.8 label="CIR, T = 1"];
quit;
