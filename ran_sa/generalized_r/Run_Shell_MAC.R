# =============================================================================
# Run_Shell_MAC_Generalized_CLI_REPO_FINAL.R
#
# Repo-ready generalized macOS/Linux runner for Ran Wei's Obj1
# simulated-annealing workflow.
#
# Choose:
#   dataset_mode <- "baumstark"
# or
#   dataset_mode <- "full"
#
# This script:
#   - preserves Ran's methodology,
#   - uses the same Main_new_C_par.R / Train_SA_C.cpp workflow,
#   - rebuilds experiment row ranges for the selected dataset,
#   - runs in batches,
#   - keeps Obj1 clean by moving raw logs into a run-specific folder,
#   - writes consolidated summaries and RDS outputs,
#   - creates optional post-run diagnostic visualizations in final/figures/,
#   - avoids user-specific absolute paths for reproducible repository use.
# =============================================================================

# -----------------------------------------------------------------------------
# PROJECT LOCATION
# -----------------------------------------------------------------------------
#
# When run with Rscript, this resolves the directory containing this script.
# When sourced interactively (for example from RStudio), it uses the source-file
# location when available and otherwise falls back to the current working
# directory.

get_script_dir <- function() {
  args_full <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args_full, value = TRUE)

  if (length(file_arg) >= 1L) {
    script_path <- sub("^--file=", "", file_arg[1])
    return(dirname(normalizePath(script_path)))
  }

  frames <- sys.frames()
  source_files <- vapply(
    frames,
    function(x) {
      if (!is.null(x$ofile)) as.character(x$ofile) else NA_character_
    },
    character(1)
  )
  source_files <- source_files[!is.na(source_files)]

  if (length(source_files) >= 1L) {
    return(dirname(normalizePath(source_files[length(source_files)])))
  }

  getwd()
}

script_dir <- get_script_dir()

required_files <- c(
  "Main_new_C_par.R",
  "Func_Support.R",
  "Train_SA_C.cpp",
  "GetpBad.cpp",
  "Getweight.cpp"
)

candidate_required <- file.path(script_dir, required_files)

if (all(file.exists(candidate_required))) {
  setwd(script_dir)
}

missing_files <- required_files[!file.exists(required_files)]

if (length(missing_files) > 0L) {
  stop(
    "Could not locate the Obj1 model files. Put this runner in Obj1 or run it ",
    "from the Obj1 directory. Missing: ",
    paste(missing_files, collapse = ", ")
  )
}

library(stringi)
library(stringr)
library(dplyr)
library(RcppEigen)
library(RcppArmadillo)
library(Rcpp)
library(foreach)
library(doParallel)
library(doMC)

source("Main_new_C_par.R")
source("Func_Support.R")

# -----------------------------------------------------------------------------
# COMMAND-LINE SETTINGS
# -----------------------------------------------------------------------------
# Example:
#   Rscript Run_Shell_MAC_Generalized_CLI.R \
#     --subset baumstark \
#     --iter 100000 \
#     --traits 1 \
#     --seed 5 \
#     --batch-size 10 \
#     --plots true
#
# The defaults match the prior repo-ready Mac runner.

parse_args <- function(args) {
  out <- list(
    subset = "baumstark",
    iter = 100000L,
    traits = 1L,
    seed = 5L,
    batch_size = 10L,
    plots = TRUE,
    data_path = "../../data/Merged_Data_5.csv",
    obj_best = 0.99
  )

  if (length(args) == 0L) {
    return(out)
  }

  i <- 1L
  while (i <= length(args)) {
    key <- args[i]

    if (key == "--help") {
      cat(
        paste0(
          "\nUsage:\n",
          "  Rscript Run_Shell_MAC_Generalized_CLI.R [options]\n\n",
          "Options:\n",
          "  --subset <baumstark|full>   Dataset subset (default: baumstark)\n",
          "  --iter <int>                SA iterations (default: 100000)\n",
          "  --traits <int>              Number of latent traits (default: 1)\n",
          "  --seed <int>                Random seed (default: 5)\n",
          "  --batch-size <int>          Experiments per batch (default: 10)\n",
          "  --plots <true|false>        Save diagnostic figures (default: true)\n",
          "  --data <path>               Path to Merged_Data_5.csv\n",
          "  --obj-best <numeric>        Starting obj_best (default: 0.99)\n",
          "  --help                      Show this help message\n\n"
        )
      )
      quit(status = 0)
    }

    if (i == length(args)) {
      stop("Missing value for argument: ", key)
    }

    value <- args[i + 1L]

    if (key == "--subset") {
      out$subset <- tolower(value)
    } else if (key == "--iter") {
      out$iter <- as.integer(value)
    } else if (key == "--traits") {
      out$traits <- as.integer(value)
    } else if (key == "--seed") {
      out$seed <- as.integer(value)
    } else if (key == "--batch-size") {
      out$batch_size <- as.integer(value)
    } else if (key == "--plots") {
      val <- tolower(value)
      if (!val %in% c("true", "false")) {
        stop("--plots must be true or false.")
      }
      out$plots <- identical(val, "true")
    } else if (key == "--data") {
      out$data_path <- value
    } else if (key == "--obj-best") {
      out$obj_best <- as.numeric(value)
    } else {
      stop("Unknown argument: ", key, ". Use --help for available options.")
    }

    i <- i + 2L
  }

  out
}

cli <- parse_args(commandArgs(trailingOnly = TRUE))

dataset_mode <- cli$subset
seed <- cli$seed
traits <- cli$traits
Iter <<- cli$iter
batch_size <- cli$batch_size
make_plots <- cli$plots
data_path <- cli$data_path

obj_best_original <- cli$obj_best
obj_best <<- obj_best_original

if (!dataset_mode %in% c("baumstark", "full")) {
  stop("--subset must be either 'baumstark' or 'full'.")
}

if (!is.finite(Iter) || Iter <= 0) {
  stop("--iter must be a positive integer.")
}

if (!is.finite(traits) || traits <= 0) {
  stop("--traits must be a positive integer.")
}

if (!is.finite(batch_size) || batch_size <= 0) {
  stop("--batch-size must be a positive integer.")
}

cat("\nRun configuration:\n")
cat("  subset     :", dataset_mode, "\n")
cat("  iterations :", Iter, "\n")
cat("  traits     :", traits, "\n")
cat("  seed       :", seed, "\n")
cat("  batch size :", batch_size, "\n")
cat("  plots      :", make_plots, "\n")
cat("  data       :", data_path, "\n\n")

# -----------------------------------------------------------------------------
# READ ORIGINAL DATA
# -----------------------------------------------------------------------------

if (!file.exists(data_path)) {
  stop(
    "Data file not found: ",
    data_path,
    "\nCurrent Obj1 directory: ",
    normalizePath(getwd())
  )
}

DB <- read.csv(
  data_path,
  fileEncoding = "latin1"
)

if (!"Experiment" %in% names(DB)) {
  stop("Column 'Experiment' was not found in Merged_Data_5.csv.")
}

# -----------------------------------------------------------------------------
# SELECT DATASET
# -----------------------------------------------------------------------------

if (dataset_mode == "baumstark") {

  if (!"GEO.accession" %in% names(DB)) {
    stop("Column 'GEO.accession' is required for Baumstark mode.")
  }

  working_data <- DB[
    grepl("Baumstark", DB$GEO.accession, ignore.case = TRUE),
    ,
    drop = FALSE
  ]

  dataset_label <- "Baumstark"

  if (nrow(working_data) == 0) {
    stop("No Baumstark rows were found.")
  }

} else if (dataset_mode == "full") {

  working_data <- DB
  dataset_label <- "Full"

} else {

  stop("dataset_mode must be either 'baumstark' or 'full'.")

}

# -----------------------------------------------------------------------------
# OUTPUT ORGANIZATION
# -----------------------------------------------------------------------------

run_id <- format(Sys.time(), "%Y%m%d_%H%M%S")

output_root <- file.path(
  "SA_outputs",
  paste0(
    "run_",
    run_id,
    "_",
    tolower(dataset_label),
    "_traits",
    traits,
    "_iter",
    Iter
  )
)

raw_log_dir <- file.path(output_root, "raw_logs")
checkpoint_dir <- file.path(output_root, "checkpoints")
final_dir <- file.path(output_root, "final")
figure_dir <- file.path(final_dir, "figures")

dir.create(raw_log_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(checkpoint_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(final_dir, recursive = TRUE, showWarnings = FALSE)

if (make_plots) {
  dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
}

cat("Dataset mode:", dataset_mode, "\n")
cat("Rows selected:", nrow(working_data), "\n")
cat("Unique experiments:", length(unique(working_data$Experiment)), "\n")
cat("Output folder:\n", normalizePath(output_root), "\n\n")

# Move any old loose logs out of Obj1 first
old_logs <- c(
  Sys.glob("run_report_*.txt"),
  Sys.glob("run_result_*.txt")
)

if (length(old_logs) > 0) {

  orphan_dir <- file.path(
    "SA_outputs",
    paste0("orphaned_logs_before_", run_id)
  )

  dir.create(orphan_dir, recursive = TRUE, showWarnings = FALSE)

  for (f in old_logs) {
    file.rename(f, file.path(orphan_dir, basename(f)))
  }

  cat(
    "Moved", length(old_logs),
    "pre-existing loose logs to:\n",
    normalizePath(orphan_dir),
    "\n\n"
  )
}

# -----------------------------------------------------------------------------
# WRITE SELECTED DATASET
# -----------------------------------------------------------------------------

input <- file.path(
  output_root,
  paste0(dataset_label, "_input.csv")
)

write.csv(
  working_data,
  input,
  row.names = FALSE,
  fileEncoding = "latin1"
)

# Read it back exactly as Main_new_C_par.R will
working_data <- read.csv(
  input,
  fileEncoding = "latin1"
)

# -----------------------------------------------------------------------------
# VALIDATE REQUIRED COLUMNS
# -----------------------------------------------------------------------------

required_cols <- c(
  "Experiment",
  "Growth.rate..1.h.",
  "Strain_Start", "Strain_End",
  "Medium_Start", "Medium_End",
  "Treatment_Start", "Treatment_End",
  "Gene_Start", "Gene_End"
)

missing_cols <- setdiff(required_cols, names(working_data))

if (length(missing_cols) > 0) {
  stop(
    "Selected dataset is missing required columns: ",
    paste(missing_cols, collapse = ", ")
  )
}

# Optional expected-value checks
if (dataset_mode == "baumstark") {

  if (nrow(working_data) != 255) {
    warning(
      "Expected 255 Baumstark rows, found ",
      nrow(working_data),
      "."
    )
  }

  if (length(unique(working_data$Experiment)) != 85) {
    warning(
      "Expected 85 Baumstark experiments, found ",
      length(unique(working_data$Experiment)),
      "."
    )
  }

} else if (dataset_mode == "full") {

  if (nrow(working_data) != 589) {
    warning(
      "Expected 589 rows in the full dataset, found ",
      nrow(working_data),
      "."
    )
  }

}

# -----------------------------------------------------------------------------
# BUILD EXPERIMENT RANGES
# -----------------------------------------------------------------------------

experiment_ranges <- working_data %>%
  mutate(row_id = row_number()) %>%
  group_by(Experiment) %>%
  summarise(
    first_row = min(row_id),
    last_row = max(row_id),
    n_rows = n(),
    .groups = "drop"
  ) %>%
  arrange(first_row)

cat("\nExperiment ranges:\n")
print(experiment_ranges)

# Ran's start:end indexing assumes each experiment is stored contiguously.
for (j in seq_len(nrow(experiment_ranges))) {

  idx <- which(
    working_data$Experiment ==
      experiment_ranges$Experiment[j]
  )

  expected <- seq(
    experiment_ranges$first_row[j],
    experiment_ranges$last_row[j]
  )

  if (!identical(
    as.integer(idx),
    as.integer(expected)
  )) {

    stop(
      "Experiment ",
      experiment_ranges$Experiment[j],
      " is not stored in one contiguous row block. ",
      "Ran's indexing requires contiguous experiment rows."
    )

  }
}

write.csv(
  experiment_ranges,
  file.path(
    final_dir,
    paste0(dataset_label, "_experiment_ranges.csv")
  ),
  row.names = FALSE
)

# -----------------------------------------------------------------------------
# LOG-MOVING HELPER
# -----------------------------------------------------------------------------

move_batch_logs <- function(experiment_ids, destination) {

  for (exp_id in experiment_ids) {

    files_to_move <- c(
      paste0("run_report_", exp_id, ".txt"),
      paste0("run_result_", exp_id, ".txt")
    )

    for (src in files_to_move) {

      if (!file.exists(src)) {
        next
      }

      dest <- file.path(destination, basename(src))

      if (file.exists(dest)) {

        stem <- tools::file_path_sans_ext(
          basename(src)
        )

        ext <- tools::file_ext(src)

        dest <- file.path(
          destination,
          paste0(
            stem,
            "_duplicate_",
            format(Sys.time(), "%H%M%S"),
            ".",
            ext
          )
        )
      }

      ok <- file.rename(src, dest)

      if (!ok) {
        ok <- file.copy(src, dest, overwrite = FALSE)

        if (ok) {
          unlink(src)
        }
      }

      if (!ok) {
        warning("Could not move log file: ", src)
      }
    }
  }
}

# -----------------------------------------------------------------------------
# RUN BATCHES
# -----------------------------------------------------------------------------

batch_starts <- seq(
  1L,
  nrow(experiment_ranges),
  by = batch_size
)

all_results <- vector(
  "list",
  length(batch_starts)
)

all_predictions <- list()
all_summary <- list()
batch_timing <- list()

prediction_counter <- 1L
summary_counter <- 1L

overall_start <- Sys.time()

for (b in seq_along(batch_starts)) {

  start_idx <- batch_starts[b]

  end_idx <- min(
    start_idx + batch_size - 1L,
    nrow(experiment_ranges)
  )

  batch <- experiment_ranges[
    start_idx:end_idx,
    ,
    drop = FALSE
  ]

  remaining <- as.integer(
    unlist(
      lapply(
        seq_len(nrow(batch)),
        function(j) {
          c(
            batch$Experiment[j],
            batch$first_row[j],
            batch$last_row[j]
          )
        }
      )
    )
  )

  cat("\n============================================================\n")
  cat(
    "Starting", dataset_label,
    "batch", b,
    "of", length(batch_starts),
    "\n"
  )
  cat(
    "Experiments:",
    paste(batch$Experiment, collapse = ", "),
    "\n"
  )
  cat("============================================================\n\n")

  print(
    matrix(
      remaining,
      ncol = 3,
      byrow = TRUE,
      dimnames = list(
        NULL,
        c(
          "Experiment",
          "StartRow",
          "EndRow"
        )
      )
    )
  )

  obj_best <<- obj_best_original

  batch_start <- Sys.time()

  batch_result <- tryCatch(
    {

      Main_new_C_par(
        input,
        seed,
        traits,
        obj_best,
        Iter,
        remaining
      )

    },
    error = function(e) {

      move_batch_logs(
        batch$Experiment,
        raw_log_dir
      )

      saveRDS(
        list(
          dataset_mode = dataset_mode,
          batch = batch,
          error = conditionMessage(e),
          time = Sys.time()
        ),
        file.path(
          checkpoint_dir,
          sprintf(
            "FAILED_batch_%02d.rds",
            b
          )
        )
      )

      stop(e)
    }
  )

  batch_end <- Sys.time()

  elapsed_minutes <- as.numeric(
    difftime(
      batch_end,
      batch_start,
      units = "mins"
    )
  )

  move_batch_logs(
    batch$Experiment,
    raw_log_dir
  )

  all_results[[b]] <- batch_result

  # checkpoint
  saveRDS(
    batch_result,
    file.path(
      checkpoint_dir,
      sprintf(
        "%s_trait%d_batch%02d_result.rds",
        dataset_label,
        traits,
        b
      )
    )
  )

  # ---------------------------------------------------------------------------
  # EXTRACT VALIDATION RESULTS
  #
  # Main_new_C_par returns:
  # [[4]] = val_result (Lab / Simu)
  # [[8]] = validation row-index list
  # ---------------------------------------------------------------------------

  val_result <- batch_result[[4]]
  va_indices <- batch_result[[8]]

  offset <- 0L

  for (j in seq_len(nrow(batch))) {

    n_test <- length(va_indices[[j]])

    take <- seq.int(
      offset + 1L,
      offset + n_test
    )

    observed <- as.numeric(
      val_result$Lab[take]
    )

    predicted <- as.numeric(
      val_result$Simu[take]
    )

    exp_id <- batch$Experiment[j]

    pred_df <- data.frame(
      batch = b,
      experiment = exp_id,
      row_index = as.integer(
        va_indices[[j]]
      ),
      observed_growth = observed,
      predicted_growth = predicted
    )

    all_predictions[[prediction_counter]] <- pred_df
    prediction_counter <- prediction_counter + 1L

    residual <- predicted - observed

    summary_df <- data.frame(
      batch = b,
      experiment = exp_id,
      n_test = n_test,
      observed_mean = mean(
        observed,
        na.rm = TRUE
      ),
      predicted_mean = mean(
        predicted,
        na.rm = TRUE
      ),
      MAE = mean(
        abs(residual),
        na.rm = TRUE
      ),
      RMSE = sqrt(
        mean(
          residual^2,
          na.rm = TRUE
        )
      )
    )

    all_summary[[summary_counter]] <- summary_df
    summary_counter <- summary_counter + 1L

    offset <- offset + n_test
  }

  batch_timing[[b]] <- data.frame(
    batch = b,
    first_experiment = batch$Experiment[1],
    last_experiment = batch$Experiment[nrow(batch)],
    n_experiments = nrow(batch),
    elapsed_minutes = elapsed_minutes
  )

  cat(
    "\nFinished batch", b,
    "in",
    round(elapsed_minutes, 2),
    "minutes.\n"
  )
}

overall_end <- Sys.time()

# -----------------------------------------------------------------------------
# CONSOLIDATE OUTPUTS
# -----------------------------------------------------------------------------

predictions_df <- bind_rows(
  all_predictions
)

summary_df <- bind_rows(
  all_summary
)

timing_df <- bind_rows(
  batch_timing
)

# Overall correlations are computed across all held-out observations.
# Individual Baumstark folds may have constant observed values, so fold-level
# correlation can be undefined even when the aggregate correlation is valid.
safe_cor <- function(x, y, method = "pearson") {
  keep <- is.finite(x) & is.finite(y)
  x <- x[keep]
  y <- y[keep]

  if (
    length(x) < 2L ||
    !is.finite(sd(x)) ||
    !is.finite(sd(y)) ||
    sd(x) == 0 ||
    sd(y) == 0
  ) {
    return(NA_real_)
  }

  cor(x, y, method = method)
}

overall_pearson <- safe_cor(
  predictions_df$observed_growth,
  predictions_df$predicted_growth,
  method = "pearson"
)

overall_spearman <- safe_cor(
  predictions_df$observed_growth,
  predictions_df$predicted_growth,
  method = "spearman"
)

overall_metrics <- data.frame(
  dataset_mode = dataset_mode,
  dataset_label = dataset_label,
  platform = "macOS_Linux",
  traits = traits,
  Iter = Iter,
  seed = seed,
  obj_best_start = obj_best_original,
  n_rows = nrow(working_data),
  n_experiments = nrow(experiment_ranges),
  MAE = mean(
    abs(
      predictions_df$predicted_growth -
        predictions_df$observed_growth
    ),
    na.rm = TRUE
  ),
  RMSE = sqrt(
    mean(
      (
        predictions_df$predicted_growth -
          predictions_df$observed_growth
      )^2,
      na.rm = TRUE
    )
  ),
  Pearson = overall_pearson,
  Spearman = overall_spearman,
  mean_bias = mean(
    predictions_df$predicted_growth -
      predictions_df$observed_growth,
    na.rm = TRUE
  ),
  median_absolute_error = median(
    abs(
      predictions_df$predicted_growth -
        predictions_df$observed_growth
    ),
    na.rm = TRUE
  ),
  elapsed_minutes = as.numeric(
    difftime(
      overall_end,
      overall_start,
      units = "mins"
    )
  )
)

master_results <- list(
  settings = list(
    dataset_mode = dataset_mode,
    dataset_label = dataset_label,
    platform = "macOS_Linux",
    data_path = data_path,
    make_plots = make_plots,
    command_line_args = commandArgs(trailingOnly = TRUE),
    seed = seed,
    traits = traits,
    Iter = Iter,
    obj_best_start = obj_best_original,
    batch_size = batch_size,
    run_id = run_id
  ),
  experiment_ranges = experiment_ranges,
  predictions = predictions_df,
  experiment_summary = summary_df,
  batch_timing = timing_df,
  overall_metrics = overall_metrics,
  ran_batch_results = all_results
)

saveRDS(
  master_results,
  file.path(
    final_dir,
    sprintf(
      "%s_trait%d_complete_results.rds",
      dataset_label,
      traits
    )
  )
)

write.csv(
  summary_df,
  file.path(
    final_dir,
    paste0(
      dataset_label,
      "_experiment_summary.csv"
    )
  ),
  row.names = FALSE
)

write.csv(
  predictions_df,
  file.path(
    final_dir,
    paste0(
      dataset_label,
      "_predictions.csv"
    )
  ),
  row.names = FALSE
)

write.csv(
  timing_df,
  file.path(
    final_dir,
    paste0(
      dataset_label,
      "_batch_timing.csv"
    )
  ),
  row.names = FALSE
)

write.csv(
  overall_metrics,
  file.path(
    final_dir,
    paste0(
      dataset_label,
      "_overall_metrics.csv"
    )
  ),
  row.names = FALSE
)

# -----------------------------------------------------------------------------
# VISUALIZATIONS
# -----------------------------------------------------------------------------

if (make_plots) {

plot_predictions <- predictions_df[
  is.finite(predictions_df$observed_growth) &
    is.finite(predictions_df$predicted_growth),
  ,
  drop = FALSE
]

plot_summary <- summary_df[
  is.finite(summary_df$observed_mean) &
    is.finite(summary_df$predicted_mean),
  ,
  drop = FALSE
]

if (nrow(plot_predictions) > 0L) {

  residuals_all <-
    plot_predictions$predicted_growth -
    plot_predictions$observed_growth

  # 1. Observed vs predicted growth
  png(
    file.path(figure_dir, "01_actual_vs_predicted_scatter.png"),
    width = 1000,
    height = 800,
    res = 120
  )

  lim <- range(
    c(
      plot_predictions$observed_growth,
      plot_predictions$predicted_growth
    ),
    finite = TRUE
  )

  plot(
    plot_predictions$observed_growth,
    plot_predictions$predicted_growth,
    xlim = lim,
    ylim = lim,
    xlab = "Observed growth rate",
    ylab = "Predicted growth rate",
    main = paste0(dataset_label, ": Observed vs Predicted Growth"),
    pch = 19,
    cex = 0.8
  )
  abline(a = 0, b = 1, lty = 2, lwd = 2)

  if (
    nrow(plot_predictions) >= 2L &&
    sd(plot_predictions$observed_growth) > 0 &&
    sd(plot_predictions$predicted_growth) > 0
  ) {
    abline(
      lm(predicted_growth ~ observed_growth, data = plot_predictions),
      lwd = 2
    )
  }

  legend(
    "topleft",
    legend = c(
      paste0("MAE = ", round(overall_metrics$MAE, 4)),
      paste0("RMSE = ", round(overall_metrics$RMSE, 4)),
      paste0("Pearson r = ", round(overall_metrics$Pearson, 3)),
      paste0("Spearman rho = ", round(overall_metrics$Spearman, 3))
    ),
    bty = "n"
  )
  dev.off()

  # 2. Residual distribution
  png(
    file.path(figure_dir, "02_residual_histogram.png"),
    width = 1000,
    height = 800,
    res = 120
  )
  hist(
    residuals_all,
    breaks = "FD",
    xlab = "Residual (predicted - observed)",
    main = paste0(dataset_label, ": Residual Distribution")
  )
  abline(v = 0, lty = 2, lwd = 2)
  abline(v = mean(residuals_all), lwd = 2)
  dev.off()

  # 3. Residuals vs predicted growth
  png(
    file.path(figure_dir, "03_residuals_vs_predicted.png"),
    width = 1000,
    height = 800,
    res = 120
  )
  plot(
    plot_predictions$predicted_growth,
    residuals_all,
    xlab = "Predicted growth rate",
    ylab = "Residual (predicted - observed)",
    main = paste0(dataset_label, ": Residuals vs Predicted Growth"),
    pch = 19,
    cex = 0.8
  )
  abline(h = 0, lty = 2, lwd = 2)
  dev.off()

  if (nrow(plot_summary) > 0L) {
    ord <- order(plot_summary$experiment)
    ps <- plot_summary[ord, , drop = FALSE]

    # 4. Mean observed and predicted growth by experiment
    png(
      file.path(figure_dir, "04_growth_by_experiment.png"),
      width = 1400,
      height = 800,
      res = 120
    )
    y_lim <- range(c(ps$observed_mean, ps$predicted_mean), finite = TRUE)
    plot(
      ps$experiment,
      ps$observed_mean,
      type = "o",
      pch = 19,
      ylim = y_lim,
      xlab = "Held-out experiment",
      ylab = "Mean growth rate",
      main = paste0(dataset_label, ": Mean Observed and Predicted Growth by Experiment")
    )
    lines(ps$experiment, ps$predicted_mean, type = "o", pch = 17)
    legend(
      "topright",
      legend = c("Observed", "Predicted"),
      pch = c(19, 17),
      lty = 1,
      bty = "n"
    )
    dev.off()

    # 5. Per-experiment MAE
    mae_order <- order(ps$MAE, decreasing = FALSE)
    mae_plot <- ps[mae_order, , drop = FALSE]

    png(
      file.path(figure_dir, "05_per_experiment_MAE.png"),
      width = 1600,
      height = 900,
      res = 120
    )
    barplot(
      mae_plot$MAE,
      names.arg = mae_plot$experiment,
      las = 2,
      cex.names = 0.65,
      xlab = "Held-out experiment (sorted by MAE)",
      ylab = "Mean absolute error",
      main = paste0(dataset_label, ": MAE by Held-out Experiment")
    )
    abline(h = overall_metrics$MAE, lty = 2, lwd = 2)
    dev.off()
  }

  # 6. Observed vs predicted distributions
  png(
    file.path(figure_dir, "06_observed_predicted_distributions.png"),
    width = 1000,
    height = 800,
    res = 120
  )
  combined_values <- c(
    plot_predictions$observed_growth,
    plot_predictions$predicted_growth
  )
  breaks <- pretty(range(combined_values, finite = TRUE), n = 20)
  hist_obs <- hist(
    plot_predictions$observed_growth,
    breaks = breaks,
    plot = FALSE
  )
  hist_pred <- hist(
    plot_predictions$predicted_growth,
    breaks = breaks,
    plot = FALSE
  )
  ymax <- max(hist_obs$density, hist_pred$density, na.rm = TRUE)
  plot(
    hist_obs,
    freq = FALSE,
    ylim = c(0, ymax),
    xlab = "Growth rate",
    main = paste0(dataset_label, ": Observed vs Predicted Distributions")
  )
  lines(hist_pred$mids, hist_pred$density, type = "o", pch = 17, lwd = 2)
  legend(
    "topright",
    legend = c("Observed", "Predicted"),
    pch = c(15, 17),
    lty = c(NA, 1),
    bty = "n"
  )
  dev.off()

  cat("\nSaved visualization files to:\n")
  cat(normalizePath(figure_dir), "\n")

} else {
  warning(
    "No finite observed/predicted pairs were available, so plots were not created."
  )
}

} else {
  cat("\nPlot generation disabled (make_plots = FALSE).\n")
}

# -----------------------------------------------------------------------------
# COMBINE RUN REPORTS
# -----------------------------------------------------------------------------

report_files <- sort(
  list.files(
    raw_log_dir,
    pattern = "^run_report_.*\\.txt$",
    full.names = TRUE
  )
)

combined_log <- file.path(
  final_dir,
  paste0(
    dataset_label,
    "_combined_run_reports.txt"
  )
)

con <- file(
  combined_log,
  open = "wt"
)

for (f in report_files) {

  writeLines(
    c(
      "",
      "================================================================",
      paste(
        "FILE:",
        basename(f)
      ),
      "================================================================",
      ""
    ),
    con
  )

  writeLines(
    readLines(
      f,
      warn = FALSE
    ),
    con
  )
}

close(con)

# -----------------------------------------------------------------------------
# FINAL SUMMARY
# -----------------------------------------------------------------------------

cat("\n============================================================\n")
cat(dataset_label, "RUN COMPLETE\n")
cat("============================================================\n")

print(overall_metrics)

cat("\nFinal outputs:\n")
cat(normalizePath(final_dir), "\n")

cat("\nRaw per-experiment logs:\n")
cat(normalizePath(raw_log_dir), "\n")

cat("\nCheckpoints:\n")
cat(normalizePath(checkpoint_dir), "\n")

if (make_plots && dir.exists(figure_dir)) {
  cat("\nFigures:\n")
  cat(normalizePath(figure_dir), "\n")
}
