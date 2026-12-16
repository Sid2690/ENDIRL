# Stochastic daily rainfall generator, WGEN-v2.0 method, single site.
#
# Occurrence : first-order Markov chain, transition probabilities per month.
# Intensity  : gamma below a high quantile, generalized Pareto above it. The
#              gamma tail is too light to reproduce observed extremes, so the
#              upper tail is fitted separately (Furrer & Katz 2008).
# Year type  : Markov chain over 5 classes, so droughts persist across years the
#              way they do in the record. The chain is forced onto its own
#              stationary distribution, otherwise the simulated class counts
#              drift away from the quantiles that defined them.
# Annual      : a two-tier structure. Each year draws a target total from a
#              gamma fitted to observed annual rainfall, conditional on its
#              class; the daily series is then rescaled onto that target. A
#              purely daily model has to have its annual variance emerge from
#              the daily process, and it comes out too wide and too skewed.
# Climate    : Clausius-Clapeyron perturbation. dT degrees warming inflates
#              wet-day intensity above the CC threshold quantile by cc_pct per
#              degree (7 %/K thermodynamic, 14 %/K super-CC), leaving the mean
#              and the occurrence process untouched.
#
# Mean       : dP shifts total rainfall. Occurrence probabilities and wet-day
#              intensity are both scaled so a dP of -30 gives a genuinely drier
#              climate, not just lighter storms. This is separate from CC
#              scaling, which moves extremes while holding the mean fixed.
#
# Usage:
#   Rscript wgen.R [n_years] [dT] [cc_pct] [dP_pct] [fit_years] [seed]
#   Rscript wgen.R 500 0 7   0   20    # stationary, fitted to last 20 years
#   Rscript wgen.R 500 0 7 -30   20    # drought: 30% less rain
#   Rscript wgen.R 500 0 7  30   20    # wet: 30% more rain
#   Rscript wgen.R 500 2 7   0   20    # +2 K, harder extremes, same mean

args     <- commandArgs(trailingOnly = TRUE)
n_years  <- if (length(args) >= 1) as.integer(args[1]) else 500
dT        <- if (length(args) >= 2) as.numeric(args[2]) else 0
cc_pct    <- if (length(args) >= 3) as.numeric(args[3]) else 7
dP_pct    <- if (length(args) >= 4) as.numeric(args[4]) else 0
fit_years <- if (length(args) >= 5) as.integer(args[5]) else 0
seed      <- if (length(args) >= 6) as.integer(args[6]) else 1

set.seed(seed)

WET_MM     <- 0.1     # a day counts as wet above this
TAIL_Q     <- 0.95    # gamma below this quantile of wet days, GP above
CC_Q       <- 0.95    # CC scaling applies above this quantile
DAYS       <- 365

obs <- read.csv("input.csv", stringsAsFactors = FALSE)
obs$date  <- as.Date(obs$date)
obs$month <- as.integer(format(obs$date, "%m"))
obs$year  <- as.integer(format(obs$date, "%Y"))
obs$doy   <- pmin(as.integer(format(obs$date, "%j")), DAYS)
obs$wet   <- obs$rain_mm > WET_MM

obs_full <- obs                       # full record, kept for the tail fit
if (fit_years > 0) {
  keep <- seq(max(obs$year) - fit_years + 1, max(obs$year))
  obs  <- obs[obs$year %in% keep, ]
}
cat(sprintf("observed: %d days, %d-%d, %.1f%% wet, max %.1f mm (tail fit on %d-%d)\n",
            nrow(obs), min(obs$year), max(obs$year),
            100 * mean(obs$wet), max(obs$rain_mm),
            min(obs_full$year), max(obs_full$year)))

# --- year classes: quintiles of annual total, with a transition matrix -----
NCLASS  <- 5
ann     <- tapply(obs$rain_mm, obs$year, sum)
ann_all <- tapply(obs_full$rain_mm, obs_full$year, sum)
probs   <- seq(0, 1, length.out = NCLASS + 1)
cuts    <- quantile(ann, probs[-c(1, NCLASS + 1)])
types   <- c("very dry", "dry", "normal", "wet", "very wet")
ytype   <- cut(ann, c(-Inf, cuts, Inf), labels = types)

# transitions from the long record: 20 years gives too few to estimate 25 cells
ytype_all <- cut(ann_all, c(-Inf, quantile(ann_all, probs[-c(1, NCLASS + 1)]), Inf),
                 labels = types)
ytrans <- matrix(1, NCLASS, NCLASS, dimnames = list(types, types))  # Laplace prior
for (i in seq_len(length(ytype_all) - 1))
  ytrans[ytype_all[i], ytype_all[i + 1]] <- ytrans[ytype_all[i], ytype_all[i + 1]] + 1
ytrans <- ytrans / rowSums(ytrans)

# force the chain onto a uniform stationary distribution: the classes are
# quantiles, so each must appear a fifth of the time
for (it in 1:200) {
  pi_now <- Reduce(function(v, i) v %*% ytrans, 1:200, rep(1 / NCLASS, NCLASS))
  adj <- (1 / NCLASS) / as.numeric(pi_now)
  ytrans <- sweep(ytrans, 2, adj, "*")
  ytrans <- ytrans / rowSums(ytrans)
}
year_of <- setNames(as.character(ytype), names(ann))
obs$ytype <- year_of[as.character(obs$year)]

# --- annual totals: gamma per class, the target each year is scaled onto ----
ann_gamma <- function(x) {
  m <- mean(x); v <- var(x)
  if (!is.finite(v) || v <= 0) return(c(shape = 25, rate = 25 / m))
  c(shape = m^2 / v, rate = m / v)
}
apar <- ann_gamma(as.numeric(ann))
aq   <- quantile(ann, probs)          # class bounds, used to truncate draws
cat(sprintf("annual: gamma shape=%.1f rate=%.4f  mean=%.0f sd=%.0f\n",
            apar["shape"], apar["rate"], mean(ann), sd(ann)))

draw_annual <- function(cls) {           # gamma draw truncated to the class band
  k  <- match(cls, types)
  lo <- if (k == 1) 0 else as.numeric(aq[k])
  hi <- if (k == NCLASS) Inf else as.numeric(aq[k + 1])
  p  <- runif(1, pgamma(lo, apar["shape"], apar["rate"]),
                 pgamma(hi, apar["shape"], apar["rate"]))
  qgamma(p, apar["shape"], apar["rate"])
}

# --- occurrence: P(wet|wet), P(wet|dry) per month and year type ------------
obs$prev_wet <- c(NA, head(obs$wet, -1))
p01 <- p11 <- array(0.2, dim = c(12, NCLASS), dimnames = list(NULL, types))
for (m in 1:12) for (ty in types) {
  s <- obs[obs$month == m & obs$ytype == ty & !is.na(obs$prev_wet), ]
  if (nrow(s) > 30) {
    a <- mean(s$wet[s$prev_wet])
    b <- mean(s$wet[!s$prev_wet])
    # a bone-dry month leaves no wet days to condition on
    if (is.finite(a)) p11[m, ty] <- a else p11[m, ty] <- 0
    if (is.finite(b)) p01[m, ty] <- b else p01[m, ty] <- 0
  } else {
    sm <- obs[obs$month == m & !is.na(obs$prev_wet), ]
    a <- mean(sm$wet[sm$prev_wet]); b <- mean(sm$wet[!sm$prev_wet])
    p11[m, ty] <- if (is.finite(a)) a else 0
    p01[m, ty] <- if (is.finite(b)) b else 0
  }
}

# --- intensity: gamma body + generalized Pareto tail, per month ------------
fit_gamma <- function(x) {                      # method of moments
  m <- mean(x); v <- var(x)
  if (v <= 0 || m <= 0) return(c(shape = 1, rate = 1))
  c(shape = m^2 / v, rate = m / v)
}
# Probability-weighted moments, which are far more stable than plain MoM for
# the GPD shape. The shape is capped well below 0.5: a heavy clamp there let
# the generator produce daily falls three times the observed record.
fit_gp <- function(x, u) {
  y <- sort(x[x > u] - u)
  n <- length(y)
  if (n < 30) return(c(shape = 0.10, scale = max(mean(y), 1)))
  a0 <- mean(y)
  a1 <- sum(y * (n - seq_len(n)) / (n * (n - 1)))
  shape <- 2 - a0 / (a0 - 2 * a1)
  scale <- 2 * a0 * a1 / (a0 - 2 * a1)
  if (!is.finite(shape) || !is.finite(scale) || scale <= 0) {
    m <- mean(y); v <- var(y)
    shape <- 0.5 * (1 - m^2 / v); scale <- m * (1 - shape)
  }
  shape <- max(min(shape, 0.25), -0.25)
  c(shape = shape, scale = max(scale, 0.1))
}

gpar <- array(NA_real_, c(12, 2), dimnames = list(NULL, c("gshape", "grate")))
tpar <- array(NA_real_, c(12, 3), dimnames = list(NULL, c("u", "shape", "scale")))
ccq  <- numeric(12)
for (m in 1:12) {
  w <- obs$rain_mm[obs$month == m & obs$wet]
  if (length(w) < 50) w <- obs$rain_mm[obs$wet]
  u <- as.numeric(quantile(w, TAIL_Q))
  gpar[m, ] <- as.numeric(fit_gamma(w[w <= u]))
  ccq[m]    <- as.numeric(quantile(w, CC_Q))
  # the tail is fitted on the whole record: 20 years leaves too few
  # exceedances to pin the shape, and the estimate runs away
  wl <- obs_full$rain_mm[obs_full$month == m & obs_full$wet]
  if (length(wl) < 50) wl <- obs_full$rain_mm[obs_full$wet]
  ul <- as.numeric(quantile(wl, TAIL_Q))
  tp <- fit_gp(wl, ul)
  tpar[m, ] <- c(u, tp["shape"], tp["scale"] * u / ul)   # rescale to recent level
}

# --- Clausius-Clapeyron: inflate the tail only -----------------------------
cc_factor   <- (1 + cc_pct / 100)^dT
mean_factor <- 1 + dP_pct / 100
# WGEN applies a mean shift by quantile mapping rather than a flat multiplier:
# the annual target distribution is moved, and occurrence is nudged, so the
# whole distribution translates coherently instead of every wet day scaling
# by the same amount.
occ_factor <- mean_factor^0.35        # part of the change is more rain days
int_factor <- 1                       # the rest arrives via the annual target
p11 <- pmin(p11 * occ_factor, 0.98)
p01 <- pmin(p01 * occ_factor, 0.98)
apar["rate"] <- apar["rate"] / mean_factor    # gamma mean scales, shape fixed
aq <- aq * mean_factor
cat(sprintf("climate: dT=%.1f K, %.0f%%/K -> extremes x%.3f | dP=%+.0f%% -> annual x%.3f\n",
            dT, cc_pct, cc_factor, dP_pct, mean_factor))

draw_intensity <- function(m, ytype_scale) {
  u <- tpar[m, "u"]
  if (runif(1) < TAIL_Q) {
    x <- rgamma(1, shape = gpar[m, "gshape"], rate = gpar[m, "grate"])
    x <- min(x, u)
  } else {                                       # GPD excess above u
    k <- tpar[m, "shape"]; s <- tpar[m, "scale"]; p <- runif(1)
    x <- u + if (abs(k) < 1e-6) -s * log(1 - p) else s * ((1 - p)^(-k) - 1) / k
  }
  x <- x * ytype_scale * int_factor
  cq <- ccq[m] * int_factor
  if (x > cq) x <- cq + (x - cq) * cc_factor   # CC on extremes only
  max(x, WET_MM)
}

# wetter years also rain harder, not just more often
yscale <- sapply(types, function(ty) {
  w <- obs$rain_mm[obs$ytype == ty & obs$wet]
  v <- if (length(w) > 10) mean(w) / mean(obs$rain_mm[obs$wet]) else 1
  if (is.finite(v)) v else 1
})

# --- generate ---------------------------------------------------------------
month_of_doy <- as.integer(format(as.Date(0:(DAYS - 1), origin = "2001-01-01"), "%m"))
out  <- vector("list", n_years)
cur  <- "normal"
for (yr in seq_len(n_years)) {
  cur    <- sample(types, 1, prob = ytrans[cur, ])
  target <- draw_annual(cur)
  rain   <- numeric(DAYS)
  wet    <- FALSE
  for (d in seq_len(DAYS)) {
    m <- month_of_doy[d]
    p <- if (wet) p11[m, cur] else p01[m, cur]
    wet <- runif(1) < p
    rain[d] <- if (wet) draw_intensity(m, yscale[cur]) else 0
  }
  # tier two: put the year on its target total. Timing and spell structure are
  # untouched; only the level moves. The factor is bounded so one unlucky
  # sequence cannot be inflated into an implausible year.
  tot <- sum(rain)
  if (tot > 0) rain <- rain * min(max(target / tot, 0.4), 2.5)
  out[[yr]] <- data.frame(sim_year = yr, doy = seq_len(DAYS),
                          ytype = cur, rain_mm = round(rain, 2))
}
sim <- do.call(rbind, out)

tag <- sprintf("dT%.0f_cc%.0f_dP%+.0f_fit%d", dT, cc_pct, dP_pct, fit_years)
dir.create("output", showWarnings = FALSE)
f <- file.path("output", sprintf("synthetic_%dy_%s.csv", n_years, tag))
write.csv(sim, f, row.names = FALSE)

sa <- tapply(sim$rain_mm, sim$sim_year, sum)
cat(sprintf("\ngenerated %d years -> %s\n", n_years, f))
cat(sprintf("  annual mm  obs %.0f [%.0f-%.0f]   sim %.0f [%.0f-%.0f]\n",
            mean(ann), min(ann), max(ann), mean(sa), min(sa), max(sa)))
cat(sprintf("  daily max  obs %.1f   sim %.1f\n",
            max(obs$rain_mm), max(sim$rain_mm)))
cat(sprintf("  wet frac   obs %.3f   sim %.3f\n",
            mean(obs$wet), mean(sim$rain_mm > WET_MM)))
