# Reference results from caustests::xtpcmg 1.1.7 for the unit tests of gmfmols.py.
# Data: sim.csv (C6 test panel, N = 10, T = 50; seed 20260928 in gen.R of C6).
suppressMessages(library(caustests))
d <- read.csv("sim.csv")
out <- list()
for (q in 2:3) for (tr in 1:2) for (rob in c(FALSE, TRUE)) for (kern in c("ba", "qs"))
  for (ctl in c("none", "x2")) {
    cv <- if (ctl == "none") NULL else "x2"
    r <- xtpcmg(d, y = "y", x = "x1", panel_id = "id", time_id = "t", model = "mg",
                q = q, controls = cv, trend = tr, kernel = kern, corr_rob = rob)
    k <- length(r$coefficients)
    out[[length(out) + 1]] <- data.frame(q = q, trend = tr, rob = rob, kern = kern,
      ctl = ctl, j = seq_len(k), b = as.numeric(r$coefficients),
      se = sqrt(diag(as.matrix(r$vcov))))
  }
res <- do.call(rbind, out)
write.csv(res, "ref_xtpcmg.csv", row.names = FALSE)
cat("R", R.version.string, "| caustests", as.character(packageVersion("caustests")), "\n")
