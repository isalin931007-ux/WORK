# ===========================================================================
# ANN 課堂實作（二）｜糖尿病病程進展預測（連續數值迴歸）
# 模型：Linear Regression (lm) 與 單隱藏層 ANN (nnet, linout = TRUE)
# 注意：本範例僅供模型教學，不能用於臨床診斷或醫療決策。
# ===========================================================================

if (!requireNamespace("nnet", quietly = TRUE)) {
  stop("尚未安裝 nnet 套件，請先執行 install.packages('nnet')。")
}

set.seed(20261025)

file_candidates <- c(
  "C:/Users/USER/Downloads/02_糖尿病病程進展/diabetes_progression.csv",
  "diabetes_progression.csv"
)
file_exists <- file_candidates[file.exists(file_candidates)]
if (length(file_exists) == 0) {
  stop("找不到 diabetes_progression.csv，請確認檔案路徑或工作目錄。")
}

dat <- read.csv(file_exists[1], stringsAsFactors = FALSE, check.names = FALSE)
cat("欄位名稱：", paste(names(dat), collapse = ", "), "\n")

# 請依實際 CSV 欄位名稱確認目標欄位（若不是 target，請修改此行）
target_col <- if ("target" %in% names(dat)) "target" else names(dat)[ncol(dat)]
stopifnot(target_col %in% names(dat))

# 預設使用除目標欄位以外的數值欄位作為特徵
num_cols <- names(dat)[vapply(dat, is.numeric, logical(1))]
features <- setdiff(num_cols, target_col)
stopifnot(length(features) >= 1)

# 移除含缺失值的列
keep_rows <- complete.cases(dat[, c(features, target_col), drop = FALSE])
dat <- dat[keep_rows, , drop = FALSE]

out_dir <- "Results_糖尿病"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

cat("[STEP 1] 檢查資料\n")
cat("有效筆數：", nrow(dat), "；特徵數：", length(features), "；目標欄位：", target_col, "\n")
print(summary(dat[, c(features, target_col)]))

# [STEP 2] 75% 訓練集 / 25% 測試集切割
n <- nrow(dat)
train_idx <- sort(sample(seq_len(n), size = floor(0.75 * n)))
train_raw <- dat[train_idx, c(features, target_col), drop = FALSE]
test_raw  <- dat[-train_idx, c(features, target_col), drop = FALSE]
cat("[STEP 2] 訓練集:", nrow(train_raw), "；測試集:", nrow(test_raw), "\n")

# [STEP 3] 僅以訓練集計算平均值與標準差進行標準化（避免資料洩漏）
train_mean <- vapply(train_raw[features], mean, numeric(1))
train_sd   <- vapply(train_raw[features], sd, numeric(1))
train_sd[train_sd == 0] <- 1

transform_X <- function(d) {
  z <- sweep(as.matrix(d[, features, drop = FALSE]), 2, train_mean, "-")
  z <- sweep(z, 2, train_sd, "/")
  out <- as.data.frame(z)
  out[[target_col]] <- d[[target_col]]
  out
}

train <- transform_X(train_raw)
test  <- transform_X(test_raw)

write.csv(
  data.frame(variable = features, mean_training = train_mean, sd_training = train_sd),
  file.path(out_dir, "01_training_scaler.csv"),
  row.names = FALSE
)

# [STEP 4] 建立 Linear Regression 基準模型
form <- as.formula(paste(target_col, "~ ."))
model_lm <- lm(form, data = train)
pred_lm <- as.numeric(predict(model_lm, newdata = test))

# [STEP 5] 建立單隱藏層 ANN（linout = TRUE 適用於連續數值輸出）
set.seed(20261025)
model_ann <- nnet::nnet(
  form,
  data = train,
  size = 6,
  linout = TRUE,
  decay = 0.01,
  maxit = 900,
  MaxNWts = 2000,
  trace = FALSE
)
pred_ann <- as.numeric(predict(model_ann, newdata = test))

# [STEP 6] 計算迴歸評估指標（RMSE, MAE, R2）
reg_metrics <- function(y_true, y_pred) {
  err <- y_true - y_pred
  rmse <- sqrt(mean(err^2))
  mae  <- mean(abs(err))
  ss_res <- sum(err^2)
  ss_tot <- sum((y_true - mean(y_true))^2)
  r2 <- if (ss_tot == 0) NA_real_ else 1 - ss_res / ss_tot
  c(RMSE = rmse, MAE = mae, R2 = r2)
}

y_test <- test[[target_col]]
report <- rbind(
  LinearRegression = reg_metrics(y_test, pred_lm),
  ANN              = reg_metrics(y_test, pred_ann)
)
print(round(report, 4))

write.csv(
  data.frame(Model = rownames(report), report, row.names = NULL),
  file.path(out_dir, "02_test_metrics.csv"),
  row.names = FALSE
)

# [STEP 7] 繪製預測值 vs. 實際值比較圖
png(file.path(out_dir, "03_pred_vs_actual.png"), width = 1100, height = 520, res = 140)
par(mfrow = c(1, 2))
rng <- range(c(y_test, pred_lm, pred_ann))

plot(y_test, pred_lm, xlim = rng, ylim = rng, pch = 19, col = "#2D7185",
     xlab = "Actual", ylab = "Predicted", main = "Linear Regression")
abline(0, 1, lty = 2, col = "gray50")

plot(y_test, pred_ann, xlim = rng, ylim = rng, pch = 19, col = "#D06F64",
     xlab = "Actual", ylab = "Predicted", main = "ANN (size = 6)")
abline(0, 1, lty = 2, col = "gray50")
invisible(dev.off())

# [STEP 8] 保存預測結果與模型
pred_out <- data.frame(
  Actual = y_test,
  Pred_LM = pred_lm,
  Pred_ANN = pred_ann
)
write.csv(pred_out, file.path(out_dir, "04_test_predictions.csv"), row.names = FALSE)

saveRDS(
  list(
    LinearRegression = model_lm,
    ANN = model_ann,
    scaler_mean = train_mean,
    scaler_sd = train_sd,
    features = features,
    target = target_col,
    seed = 20261025
  ),
  file.path(out_dir, "05_fitted_models.rds")
)

cat("\n完成。結果已存於：", normalizePath(out_dir), "\n")