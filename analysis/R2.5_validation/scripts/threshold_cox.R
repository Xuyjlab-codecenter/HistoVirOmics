suppressPackageStartupMessages(library(survival))
d <- read.csv('threshold_sweep/threshold_sweep_input.csv', stringsAsFactors=FALSE)
names(d)[names(d)=='S0_x'] <- 'S0'; names(d)[names(d)=='S1_x'] <- 'S1'; names(d)[names(d)=='S2_x'] <- 'S2'
d$stage_n <- 'Missing'
s <- toupper(trimws(d$stage))
d$stage_n[grepl('^STAGE ?I($|A|B)', s)] <- 'I'
d$stage_n[grepl('^STAGE ?II($|A|B)', s)] <- 'II'
d$stage_n[grepl('^STAGE ?III', s)] <- 'III'
d$stage_n[grepl('^STAGE ?IV', s)] <- 'IV'
d$stage_n[d$stage_n=='Missing'] <- 'Missing'
d$stage_n <- factor(d$stage_n, levels=c('I','II','III','IV','Missing'))
d$sex <- factor(d$sex); d$chemotherapy <- factor(d$chemotherapy)
d$age_c <- d$age - median(d$age, na.rm=TRUE)
out <- list()
for (th in c(0.5,0.6,0.7)) {
  x <- d[d$threshold==th,]
  x <- x[!is.na(x$S0) & !is.na(x$S1) & !is.na(x$S2),]
  for (sc in c('S0','S1','S2')) {
    x$score <- as.numeric(scale(x[[sc]]))
    f <- as.formula(paste('Surv(os_time_days, os_event) ~ score + age_c + sex + stage_n + chemotherapy'))
    fit <- coxph(f, data=x, weights=sampling_weight, cluster=case_submitter_id)
    cf <- summary(fit)$coefficients
    ci <- summary(fit)$conf.int
    # weighted C
    x$lp <- predict(fit, type='lp')
    cc <- concordance(Surv(os_time_days, os_event) ~ lp, data=x, weights=sampling_weight, reverse=TRUE)
    fit0 <- coxph(f, data=x)
    cf0 <- summary(fit0)$coefficients
    ci0 <- summary(fit0)$conf.int
    out[[length(out)+1]] <- data.frame(threshold=th, score=sc, n=nrow(x), events=sum(x$os_event),
      hr=ci[1,'exp(coef)'], lo=ci[1,'lower .95'], hi=ci[1,'upper .95'], p=cf[1,'Pr(>|z|)'],
      cindex=as.numeric(cc$concordance),
      hr_unweighted=ci0[1,'exp(coef)'], lo_unweighted=ci0[1,'lower .95'],
      hi_unweighted=ci0[1,'upper .95'], p_unweighted=cf0[1,'Pr(>|z|)'])
  }
}
res <- do.call(rbind,out)
write.csv(res,'threshold_sweep/cox_results.csv',row.names=FALSE)
print(res, row.names=FALSE)
# correlations with bulk
if (all(c('MKI67_log2TPM','G2M_z','S1_z') %in% names(d))) {
  cor <- list()
  for (th in c(0.5,0.6,0.7)) {
    x <- d[d$threshold==th,]
    for (pair in list(c('S0','G2M_z'),c('S1','S1_z'),c('S2','MKI67_log2TPM'))) {
      ok <- !is.na(x[[pair[1]]]) & !is.na(x[[pair[2]]])
      ct <- cor.test(x[[pair[1]]][ok], x[[pair[2]]][ok], method='spearman')
      cor[[length(cor)+1]] <- data.frame(threshold=th, score=pair[1], bulk=pair[2],
        n=sum(ok), rho=unname(ct$estimate), p=ct$p.value)
    }
  }
  cor <- do.call(rbind,cor); write.csv(cor,'threshold_sweep/bulk_correlations_by_threshold.csv',row.names=FALSE)
  print(cor, row.names=FALSE)
}
