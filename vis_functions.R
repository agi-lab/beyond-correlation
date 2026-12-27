# ============================================================
# concenVis: visualising dependence
#
# Tools for exploring dependence among three or more variables,
# including structure that pairwise measures such as correlation can
# miss. The package has:
#   * rank-colour scatterplots, 2D or 3D, in which points are plotted
#     by their ranks and coloured by the rank of one more variable
#     (plotRankColour(), plotRankColourInteractive());
#   * a 3D concentration-index plot, which shows where points are
#     more or less concentrated than under independence (prepare3d(),
#     plotConcentration3d(), plotConcentration3dInteractive()).
#
# The concentration index needs the fraction of a ball that lies inside
# the unit cube. That is computed with the sphere-cuboid geometry of
# Freireich, B., Kodam, M. and Wassgren, C. (2010), "An exact method for
# determining local solid fractions in discrete element method
# simulations", AIChE Journal, 56(12), 3036-3048; it is only a
# computational tool, not the focus of the package.
#
# Naming convention: functions whose names start with a dot (for
# example `.faceFraction()`) are internal helpers that are not meant to
# be called directly. The others are for users.
# ============================================================

# ============================================================
# Libraries
# ============================================================
library(ggplot2)
library(plotly)
# install.packages("dbscan")

# ============================================================
# FUNCTIONS
# ============================================================

# Fraction of a ball's volume beyond a single cube face
#
# The classic spherical-cap-volume formula, expressed as a fraction of the
# full ball volume: `(3q^2 - q^3)/4` where `q = d/radius`. Used as the base
# case that `.edgeFraction()`/`.cornerFraction()` build on via
# inclusion-exclusion.
#
# @param d Cap height -- NOT the raw distance from the ball centre to the
#   face, but `radius - distance`, i.e. how far the ball pokes past the
#   face. Callers (`.ballInsideRatio()`) are responsible for that
#   conversion.
# @param radius Ball radius.
# @return The fraction (in `[0,1]`) of the ball's volume that lies beyond
#   the face.
# 
.faceFraction <- function(d, radius) {
  q <- d / radius
  (3 * q^2 - q^3) / 4
}

# Fraction of a ball's volume beyond two perpendicular cube faces at once
#
# The pairwise inclusion-exclusion correction term needed near a cube
# edge: subtracting `.faceFraction()` for each of two nearby faces
# separately double-subtracts the sliver that's beyond *both*, and this
# adds it back. Closed form from Freireich et al. (2010); the `atan2`
# terms come from integrating the 2D disk-corner area (itself an
# arcsin/arctan quantity) along the third axis. Includes the two
# degenerate limits where the ball's centre sits exactly on one of the
# two faces.
#
# @param d1,d2 Cap heights for the two faces (see `.faceFraction()`).
# @param radius Ball radius.
# @return The fraction (in `[0,1]`) of the ball's volume beyond both
#   faces simultaneously.
# 
.edgeFraction <- function(d1, d2, radius) {
  a <- 1 - d1 / radius
  b <- 1 - d2 / radius
  tolerance <- sqrt(.Machine$double.eps)

  if (abs(a) < tolerance) return(.faceFraction(d2, radius) / 2)
  if (abs(b) < tolerance) return(.faceFraction(d1, radius) / 2)

  xSquared <- 1 - a^2 - b^2
  if (xSquared <= 0) return(0)
  x <- sqrt(xSquared)

  (
    2 * a * b * x -
      (3 * a - a^3) * atan2(x, b) -
      (3 * b - b^3) * atan2(x, a) +
      2 * atan2(x * a, b) +
      2 * atan2(x * b, a)
  ) / (4 * pi)
}

# Fraction of a ball's volume beyond three mutually perpendicular cube
# faces at once
#
# The triple inclusion-exclusion correction term needed near a cube
# corner (`|A intersect B intersect C|`). Same derivation lineage as
# `.edgeFraction()`, one dimension further in; includes degenerate
# limits for when the centre sits exactly on one, two, or effectively
# all three faces.
#
# @param d1,d2,d3 Cap heights for the three faces (see `.faceFraction()`).
# @param radius Ball radius.
# @return The fraction (in `[0,1]`) of the ball's volume beyond all three
#   faces simultaneously.
# 
.cornerFraction <- function(d1, d2, d3, radius) {
  a <- 1 - d1 / radius
  b <- 1 - d2 / radius
  c <- 1 - d3 / radius
  tolerance <- sqrt(.Machine$double.eps)

  if (a^2 + b^2 + c^2 >= 1) return(0)
  if (abs(a) < tolerance) return(.edgeFraction(d2, d3, radius) / 2)
  if (abs(b) < tolerance) return(.edgeFraction(d1, d3, radius) / 2)
  if (abs(c) < tolerance) return(.edgeFraction(d1, d2, radius) / 2)

  A <- sqrt(1 - a^2 - c^2)
  B <- sqrt(1 - b^2 - c^2)

  .edgeFraction(d1, d2, radius) / 2 -
    (
      6 * a * b * c -
        2 * a * A * c -
        2 * b * B * c -
        (3 * b - b^3) * atan2(c, B) -
        (3 * a - a^3) * atan2(c, A) +
        (3 * c - c^3) * (atan2(A, a) - atan2(b, B)) +
        2 * (atan2(c * a, A) + atan2(c * b, B))
    ) / (8 * pi)
}

# Fraction of one ball's volume that lies inside the unit cube
#
# Figures out which of the cube's 6 faces (if any) the ball actually
# pokes past, then applies the matching inclusion-exclusion combination
# of `.faceFraction()`/`.edgeFraction()`/`.cornerFraction()`: 0 faces
# crossed needs no correction, 1 needs one cap subtracted, 2 (near an
# edge) needs both caps subtracted and the edge term added back, 3 (near
# a corner) needs the full three-way inclusion-exclusion. A calibrated
# `radius` is always well under 0.5, so a single axis can never be close
# to both of its faces at once -- each axis contributes at most one
# "crossed" entry.
#
# @param point A numeric vector of length 3 (the ball's centre, each
#   coordinate in `[0,1]`) -- in practice one row of rank-transformed
#   data, passed in via `apply()` by `boundaryRatio()`, which is defined
#   below.
# @param radius Ball radius.
# @return The fraction (in `[0,1]`) of the ball's volume inside
#   `[0,1]^3`.
# 
.ballInsideRatio <- function(point, radius) {
  overlaps <- numeric(0)
  for (coordinate in point) {
    if (coordinate < radius) {
      overlaps <- c(overlaps, radius - coordinate)
    }
    if (1 - coordinate < radius) {
      overlaps <- c(overlaps, radius - (1 - coordinate))
    }
  }

  numberCrossed <- length(overlaps)
  if (numberCrossed == 0) insideRatio <- 1
  if (numberCrossed == 1) {
    insideRatio <- 1 - .faceFraction(overlaps[1], radius)
  }
  if (numberCrossed == 2) {
    insideRatio <- 1 -
      .faceFraction(overlaps[1], radius) -
      .faceFraction(overlaps[2], radius) +
      .edgeFraction(overlaps[1], overlaps[2], radius)
  }
  if (numberCrossed == 3) {
    faceTotal <- sum(vapply(overlaps, .faceFraction, numeric(1), radius = radius))
    edgeTotal <-
      .edgeFraction(overlaps[1], overlaps[2], radius) +
      .edgeFraction(overlaps[1], overlaps[3], radius) +
      .edgeFraction(overlaps[2], overlaps[3], radius)
    cornerTotal <- .cornerFraction(
      overlaps[1], overlaps[2], overlaps[3], radius
    )
    insideRatio <- 1 - faceTotal + edgeTotal - cornerTotal
  }

  # The ratio is mathematically within [0, 1]; this only guards against
  # floating-point error (e.g. 1.0000000001) in the formulas above.
  max(0, min(1, insideRatio))
}

# Boundary-correction ratio for every row of a dataset
#
# Row-wise wrapper around `.ballInsideRatio()`: the fraction of a
# radius-`radius` ball centred at each point that actually lies inside
# `[0,1]^3`. This is the correction applied to raw neighbour counts so
# that points near a face/edge/corner aren't systematically
# under-counted relative to interior points.
#
# @param data A data.frame or matrix with exactly 3 columns, each in
#   `[0,1]`.
# @param radius Ball radius.
# @return A data.frame with columns `insideRatio` (in `(0,1]`) and
#   `cutOutRatio` (`1 - insideRatio`).
boundaryRatio <- function(data, radius) {
  .checkRadius(radius)
  data <- .checkUnitCube(data, "data")
  insideRatio <- apply(data, 1, .ballInsideRatio, radius = radius)
  data.frame(
    insideRatio = insideRatio,
    cutOutRatio = 1 - insideRatio
  )
}

# Boundary-adjusted (unsmoothed) concentration at each observation
#
# For every row of `data`, counts the other observations within `radius`
# (a fixed-radius neighbour search) and divides the count by the number of
# other observations to get a raw concentration. That is then divided by the
# fraction of the radius-`radius` ball that lies inside the unit cube
# (`boundaryRatio()`), so that points near a face, edge or corner are not
# under-counted. No smoothing is applied here.
#
# Used by `pointDensity()`, and by `pointDensityGrid()` when
# `smooth = TRUE` (which needs the adjusted concentration at each
# observation).
#
# @param data A matrix with exactly 3 columns, each in `[0,1]`.
# @param radius Ball radius.
# @param denominator What to divide the raw neighbour count by --
#   `n - 1` when `data` is being queried against itself (excluding the
#   point itself), `n` when querying from a separate set of locations
#   (e.g. grid centres, which aren't part of the sample).
# @return A list with `neighbours` (the raw `dbscan::frNN()` result),
#   `neighbourCount`, `insideRatio`, `cutOutRatio`, `rawConcentration`,
#   and `adjustedConcentration`.
# 
.adjustedConcentrationAt <- function(data, radius, denominator) {
  neighbours <- dbscan::frNN(
    x = data,
    eps = radius,
    sort = FALSE,
    search = "kdtree",
    approx = 0
  )
  neighbourCount <- lengths(neighbours$id)
  rawConcentration <- neighbourCount / denominator
  ratios <- boundaryRatio(data, radius)
  list(
    neighbours = neighbours,
    neighbourCount = neighbourCount,
    insideRatio = ratios$insideRatio,
    cutOutRatio = ratios$cutOutRatio,
    rawConcentration = rawConcentration,
    adjustedConcentration = rawConcentration / ratios$insideRatio
  )
}

# Inverse-distance-weighted smoothing of one point's concentration
#
# Boglioni Beaulieu (2023), Eq. 3.3.11: a weighted average of a point's
# own adjusted concentration and its neighbours', weights inversely
# proportional to distance. The point itself is given the same weight as
# its closest neighbour (avoiding an undefined `1/0`); a point with no
# neighbours within radius just keeps its own value; a point whose only
# neighbours are exact duplicates (distance 0) falls back to a plain
# mean, avoiding `Inf` weights.
#
# @param selfValue The point's own adjusted concentration.
# @param neighbourValues Adjusted concentrations of its neighbours.
# @param neighbourDistances Distances to those same neighbours, same
#   order and length as `neighbourValues`.
# @return The smoothed concentration for this one point.
# 
.weightedSmooth <- function(selfValue, neighbourValues, neighbourDistances) {
  if (!length(neighbourValues)) return(selfValue)

  positiveDistances <- neighbourDistances[neighbourDistances > 0]
  if (!length(positiveDistances)) {
    return(mean(c(selfValue, neighbourValues)))
  }

  closestDistance <- min(positiveDistances)
  neighbourDistances[neighbourDistances == 0] <- closestDistance
  weighted.mean(
    c(selfValue, neighbourValues),
    c(1 / closestDistance, 1 / neighbourDistances)
  )
}

# Concentration index at every observation
#
# The full observation-centred pipeline: neighbour search,
# boundary-adjusted concentration (`.adjustedConcentrationAt()`), then
# inverse-distance smoothing (`.weightedSmooth()`) at each of the `n`
# rows in turn.
#
# @param data A data.frame or matrix with exactly 3 columns, each in
#   `[0,1]` (typically rank-transformed data).
# @param radius Ball radius.
# @param smooth If `TRUE` (default), apply the inverse-distance smoothing
#   described above. If `FALSE`, no smoothing is done and `concentration`
#   is the boundary-adjusted concentration itself.
# @return `data` with additional columns: `neighbourCount`,
#   `insideRatio`, `cutOutRatio`, `rawConcentration` and `concentration`.
#   `concentration` is the boundary-adjusted concentration index
#   (`rawConcentration / insideRatio`) if `smooth = FALSE`, and its
#   inverse-distance-smoothed version if `smooth = TRUE`. It is the
#   quantity that is coloured and plotted.
pointDensity <- function(data, radius, smooth = TRUE) {
  originalData <- as.data.frame(data)
  data <- .checkUnitCube(data, "data")
  .checkRadius(radius)
  n <- nrow(data)
  if (n < 2L) stop("At least two observations are required.")

  base <- .adjustedConcentrationAt(data, radius, denominator = n - 1)
  concentration <- base$adjustedConcentration

  if (isTRUE(smooth)) {
    for (i in seq_len(n)) {
      neighbourIds <- base$neighbours$id[[i]]
      concentration[i] <- .weightedSmooth(
        base$adjustedConcentration[i],
        base$adjustedConcentration[neighbourIds],
        base$neighbours$dist[[i]]
      )
    }
  }

  cbind(
    originalData,
    neighbourCount = base$neighbourCount,
    insideRatio = base$insideRatio,
    cutOutRatio = base$cutOutRatio,
    rawConcentration = base$rawConcentration,
    concentration = concentration
  )
}

# Concentration index on a fixed grid
#
# Alternative to `pointDensity()` (Boglioni Beaulieu 2023, Sec. 3.3.2.5):
# evaluates the concentration index at a fixed set of grid centres
# instead of at every observation. Better suited to large samples, where
# a per-observation scatterplot gets cluttered. When `smooth = TRUE`,
# the smoothing step at each grid centre draws on the *observations*
# surrounding it (via `.adjustedConcentrationAt()` on `data`, not
# `grid`) -- a grid centre isn't part of the sample, so this is a
# distinct computation from `pointDensity()`'s own smoothing, just
# sharing the same underlying helpers.
#
# @param data A matrix with exactly 3 columns, each in `[0,1]` (the
#   observed sample).
# @param grid A matrix with exactly 3 columns, each in `[0,1]` (the
#   evaluation locations).
# @param radius Ball radius.
# @param smooth If `TRUE` (default), apply the same inverse-distance
#   smoothing as `pointDensity()`, using the observations surrounding
#   each grid centre. If `FALSE`, no smoothing is done and `concentration`
#   is the boundary-adjusted concentration at each grid centre.
# @return A data.frame with one row per grid centre and the same
#   concentration-related columns as `pointDensity()`.
pointDensityGrid <- function(data, grid, radius, smooth = TRUE) {
  data <- .checkUnitCube(data, "data")
  grid <- .checkUnitCube(grid, "grid")
  .checkRadius(radius)
  n <- nrow(data)
  if (n < 2L) stop("At least two observations are required.")

  # Query observations around grid centres. Unlike the observation-centred
  # estimator, a grid centre is not part of the sample, so the denominator is n.
  gridNeighbours <- dbscan::frNN(
    x = data,
    query = grid,
    eps = radius,
    sort = FALSE,
    search = "kdtree",
    approx = 0
  )

  neighbourCount <- lengths(gridNeighbours$id)
  rawConcentration <- neighbourCount / n
  ratios <- boundaryRatio(grid, radius)
  adjustedConcentration <- rawConcentration / ratios$insideRatio
  concentration <- adjustedConcentration

  if (isTRUE(smooth)) {
    # Equation 3.3.11 requires adjusted concentrations at the observations
    # surrounding each evaluation location.
    observationConcentration <- .adjustedConcentrationAt(
      data, radius, denominator = n - 1
    )$adjustedConcentration

    for (i in seq_len(nrow(grid))) {
      ids <- gridNeighbours$id[[i]]
      concentration[i] <- .weightedSmooth(
        adjustedConcentration[i],
        observationConcentration[ids],
        gridNeighbours$dist[[i]]
      )
    }
  }

  data.frame(
    x = grid[, 1],
    y = grid[, 2],
    z = grid[, 3],
    neighbourCount = neighbourCount,
    insideRatio = ratios$insideRatio,
    cutOutRatio = ratios$cutOutRatio,
    rawConcentration = rawConcentration,
    concentration = concentration
  )
}

# Convert concentration values to colour scores
#
# Turns the concentration values from `pointDensity()` or
# `pointDensityGrid()` into scores between 0 and 1 that the plotting
# functions use to colour points. A score of 0 is the lowest-density end
# of the colour scale (blue), 0.5 is white, and 1 is the highest-density
# end (red).
#
# White is placed at the concentration you would expect if the three
# variables were mutually independent, which is the volume of the ball,
# `4 * pi * radius^3 / 3`. Points more concentrated than that are
# coloured towards red, and points less concentrated towards blue. The
# colours between the two ends use the power transform in Boglioni
# Beaulieu (2023, Eq. 3.3.9), chosen so that independence lands on
# exactly 0.5.
#
# The `scale` argument sets where the blue and red ends are:
#
# * `"absolute"` (default): blue is a concentration of 0 and red is a
#   fixed maximum that depends only on `radius`, not on your data. The
#   same colour therefore means the same thing in every plot, so plots of
#   different datasets can be compared. The `bound` argument chooses the
#   maximum: `"comonotonic"` (default) uses `2 * radius / sqrt(3)`, the
#   concentration under the comonotonic copula (Boglioni Beaulieu 2023,
#   Eq. 3.3.7), which serves as a benchmark for extreme dependence;
#   points that are more concentrated than this simply get the maximum
#   colour. `"theoretical"` uses the strict upper bound `2 * radius`,
#   which gives paler reds.
# * `"relative"`: blue and red are the smallest and largest
#   concentrations in your sample. This stretches the colours to bring out
#   subtle structure, but colours can't be compared between datasets. It
#   needs the sample to contain concentrations both below and above the
#   independence level. If every point is on the same side (possible with
#   very strong dependence), the function stops with an error. Use
#   `"absolute"` in that case.
#
# @param concentration Numeric vector of concentration values, usually
#   the `concentration` column from `pointDensity()` or
#   `pointDensityGrid()`.
# @param radius The ball radius that was used to compute those values.
# @param scale `"absolute"` (default) or `"relative"`; see Details.
# @param bound `"comonotonic"` (default) or `"theoretical"`. Only used
#   when `scale = "absolute"`.
# @return A numeric vector of scores between 0 and 1, the same length as
#   `concentration`. Values beyond the blue or red end are set to
#   0 or 1.
concentrationColourScore <- function(
    concentration,
    radius,
    scale = c("absolute", "relative"),
    bound = c("comonotonic", "theoretical")) {
  scale <- match.arg(scale)
  bound <- match.arg(bound)
  .checkRadius(radius)
  if (!is.numeric(concentration) || anyNA(concentration)) {
    stop("`concentration` must be numeric with no missing values.",
         call. = FALSE)
  }
  b <- 4 * pi * radius^3 / 3

  if (scale == "absolute") {
    a <- 0
    c <- if (bound == "comonotonic") 2 * radius / sqrt(3) else 2 * radius
  } else {
    a <- min(concentration)
    c <- max(concentration)
    if (!(a < b && b < c)) {
      stop("Relative scaling requires min(h) < independence baseline < max(h).")
    }
  }

  beta <- -log(2) / log((b - a) / (c - a))
  score <- ((concentration - a) / (c - a))^beta
  pmax(0, pmin(1, score))
}

# Validate that all named columns exist in a data.frame
#
# Errors early with the actual missing column name(s), rather than
# letting `data[[missingColumn]]` silently return `NULL` and fail later
# with a cryptic error from deep inside `stats::ecdf()` that never
# mentions the real cause.
#
# @param data A data.frame.
# @param columns A character vector of column names to check for.
# @return Nothing (called for its side effect of erroring, or not).
# 
.checkColumns <- function(data, columns) {
  missing <- setdiff(columns, names(data))
  if (length(missing)) {
    stop(
      "Column(s) not found in data: ", paste(missing, collapse = ", "),
      call. = FALSE
    )
  }
}

# Keep the rows of a data.frame that can be plotted
#
# Checks that the named columns exist and are numeric, then drops every
# row with a missing value in any of them, with a warning saying how many
# rows were dropped. Used by the functions that take raw data
# (`prepare3d()` and the rank-colour plots).
#
# @param data A data.frame (or something `as.data.frame()` accepts).
# @param columns A character vector of column names.
# @return `data` as a data.frame, without the rows that have missing
#   values in `columns`.
.usableRows <- function(data, columns) {
  data <- as.data.frame(data)
  .checkColumns(data, columns)
  notNumeric <- columns[!vapply(data[columns], is.numeric, logical(1))]
  if (length(notNumeric)) {
    stop(
      "Column(s) must be numeric: ", paste(notNumeric, collapse = ", "),
      call. = FALSE
    )
  }
  complete <- stats::complete.cases(data[columns])
  if (!all(complete)) {
    warning(
      "Removed ", sum(!complete), " row(s) with missing values in ",
      paste(columns, collapse = ", "), ".",
      call. = FALSE
    )
    data <- data[complete, , drop = FALSE]
  }
  data
}

# Check that a ball radius is usable
#
# The boundary correction assumes a ball can cross at most one face per
# axis, which holds for any radius up to 0.5.
#
# @param radius The radius to check.
# @return `radius`, invisibly (called for its side effect of erroring).
.checkRadius <- function(radius) {
  if (!is.numeric(radius) || length(radius) != 1L || is.na(radius) ||
      radius <= 0 || radius > 0.5) {
    stop("`radius` must be a single number in (0, 0.5]; the boundary ",
         "correction assumes a ball can cross at most one face per axis.",
         call. = FALSE)
  }
  invisible(radius)
}

# Check that points lie in the unit cube
#
# The lower-level functions (`pointDensity()`, `pointDensityGrid()` and
# `boundaryRatio()`) work on data that has already been rank-transformed,
# so they need exactly three numeric columns, no missing values, and
# every value in `[0,1]`.
#
# @param x A matrix or data.frame.
# @param name The argument name, used in error messages.
# @return `x` as a numeric matrix.
.checkUnitCube <- function(x, name = "data") {
  x <- as.matrix(x)
  if (!is.numeric(x) || ncol(x) != 3L) {
    stop("`", name, "` must have exactly three numeric columns.",
         call. = FALSE)
  }
  if (anyNA(x)) {
    stop("`", name, "` must not contain missing values.", call. = FALSE)
  }
  if (any(x < 0 | x > 1)) {
    stop("All values in `", name, "` must lie in [0, 1]; rank-transform ",
         "the data first (for example with `prepare3d()`).", call. = FALSE)
  }
  x
}

# Default radius from the sample size
#
# `constant * n^power`, with a clear error if the sample is so small that
# this exceeds 0.5, the largest radius the boundary correction supports.
#
# @param n Sample size.
# @param constant,power The constants of the rule.
# @return The radius.
.defaultRadius <- function(n, constant, power) {
  radius <- constant * n^power
  if (radius > 0.5) {
    stop(
      "With only ", n, " observations the default radius (",
      signif(radius, 3), ") is larger than 0.5, the largest radius ",
      "supported. Supply `radius` yourself, or use more data.",
      call. = FALSE
    )
  }
  radius
}

# Prepare data for a 3D concentration-index plot
#
# Rank-transforms three variables to `[0,1]` (via `stats::ecdf()`),
# estimates the concentration index (`pointDensity()` or
# `pointDensityGrid()` depending on `method`), and maps it to a colour
# score (`concentrationColourScore()`). The result is what
# `plotConcentration3d()`/`plotConcentration3dInteractive()` plot.
#
# @param data A data.frame. Rows with a missing value in `var1`, `var2`
#   or `var3` are dropped, with a warning.
# @param var1,var2,var3 Column names (strings).
# @param method `"concentration"` (evaluate at every observation) or
#   `"grid"` (evaluate on a fixed `gridSize^3` lattice instead).
# @param radius Ball radius. If `NULL` (default), calibrated from the
#   sample size: `0.61 * n^(-0.18)` for `method = "concentration"` (the
#   "1% Rule" of Boglioni Beaulieu 2023, Sec. 3.3.2.3, Eq. 3.3.13), or
#   `0.69 * n^(-0.22)` for `method = "grid"` (the "2% Rule" of Boglioni
#   Beaulieu 2023, Appendix 3.C, Eq. 3.C.1, which was used for the
#   grid-based example figures in the thesis).
# @param colourScale `"absolute"` or `"relative"`; see
#   `concentrationColourScore()`.
# @param bound `"comonotonic"` or `"theoretical"`; see
#   `concentrationColourScore()`. Only matters when `colourScale =
#   "absolute"`.
# @param gridSize Number of grid levels per axis (`method = "grid"`
#   only, ignored otherwise); the grid has `gridSize^3` cells in total,
#   evenly spaced strictly inside `(0,1)` (never exactly on the
#   boundary).
# @param smooth If `TRUE` (default), apply the inverse-distance smoothing
#   of Boglioni Beaulieu (2023, Eq. 3.3.11). If `FALSE`, the colours are
#   based on the unsmoothed (boundary-adjusted) concentration. Passed
#   through to `pointDensity()` or `pointDensityGrid()`. Either way, the
#   `concentration` column of the prepared data holds the values that are
#   coloured.
# @return An object of class `"concentration3d"`, a list with elements
#   `data` (the prepared data.frame), `variables`, `radius`,
#   `colourScale`, `bound`, `method` (`"concentration"` or `"grid"`) and
#   `smooth`; the grid branch additionally carries `gridSize` and
#   `nObservations`.
prepare3d <- function(
    data,
    var1,
    var2,
    var3,
    method = c("concentration", "grid"),
    radius = NULL,
    colourScale = c("absolute", "relative"),
    bound = c("comonotonic", "theoretical"),
    gridSize = 8L,
    smooth = TRUE) {
  data <- .usableRows(data, c(var1, var2, var3))
  method <- match.arg(method)
  colourScale <- match.arg(colourScale)
  bound <- match.arg(bound)

  U <- data.frame(
    x = stats::ecdf(data[[var1]])(data[[var1]]),
    y = stats::ecdf(data[[var2]])(data[[var2]]),
    z = stats::ecdf(data[[var3]])(data[[var3]])
  )

  if (method == "concentration") {
    if (is.null(radius)) radius <- .defaultRadius(nrow(U), 0.61, -0.18)

    results <- pointDensity(U, radius, smooth = smooth)
    results$colourScore <- concentrationColourScore(
      results$concentration, radius, colourScale, bound
    )

    plotData <- data.frame(
      x = U$x,
      y = U$y,
      z = U$z,
      originalX = data[[var1]],
      originalY = data[[var2]],
      originalZ = data[[var3]],
      neighbourCount = results$neighbourCount,
      insideRatio = results$insideRatio,
      cutOutRatio = results$cutOutRatio,
      rawConcentration = results$rawConcentration,
      concentration = results$concentration,
      colourScore = results$colourScore
    )

    return(structure(
      list(
        data = plotData,
        variables = c(var1, var2, var3),
        radius = radius,
        colourScale = colourScale,
        bound = bound,
        method = "concentration",
        smooth = isTRUE(smooth)
      ),
      class = "concentration3d"
    ))
  }

  # method == "grid"
  gridSize <- as.integer(gridSize)
  if (length(gridSize) != 1L || is.na(gridSize) || gridSize < 2L) {
    stop("gridSize must be a single integer of at least 2.")
  }
  if (is.null(radius)) radius <- .defaultRadius(nrow(U), 0.69, -0.22)

  # Create grid centres strictly inside the cube, at levels 1/(gridSize + 1),
  # ..., gridSize/(gridSize + 1) on each axis (gridSize^3 locations). For
  # example, if gridSize = 8, the levels are 1/9, ..., 8/9 and there are
  # 512 locations.
  gridLevels <- seq(0, 1, length.out = gridSize + 2L)
  gridLevels <- gridLevels[-c(1L, length(gridLevels))]
  grid <- expand.grid(
    x = gridLevels,
    y = gridLevels,
    z = gridLevels,
    KEEP.OUT.ATTRS = FALSE
  )

  results <- pointDensityGrid(U, grid, radius, smooth = smooth)
  results$colourScore <- concentrationColourScore(
    results$concentration, radius, colourScale, bound
  )

  # Marker size for the 3D plots: each point's concentration as a fraction
  # of the largest concentration, so sizes lie in [0, 1] and the densest
  # point gets 1. `plotConcentration3d()` and
  # `plotConcentration3dInteractive()` scale this to the actual marker size.
  # If the maximum is not a positive finite number (for example, no point
  # has any neighbours, so every concentration is 0), there is nothing to
  # scale by, so every point gets size 0 instead of NaN or Inf.
  maximumConcentration <- max(results$concentration)
  if (is.finite(maximumConcentration) && maximumConcentration > 0) {
    results$sphereSize <- results$concentration / maximumConcentration
  } else {
    results$sphereSize <- rep(0, nrow(results))
  }

  results$originalX <- NA_real_
  results$originalY <- NA_real_
  results$originalZ <- NA_real_
  plotData <- results[, c(
    "x", "y", "z",
    "originalX", "originalY", "originalZ",
    "neighbourCount", "insideRatio", "cutOutRatio",
    "rawConcentration", "concentration",
    "colourScore", "sphereSize"
  )]

  structure(
    list(
      data = plotData,
      variables = c(var1, var2, var3),
      radius = radius,
      colourScale = colourScale,
      bound = bound,
      method = "grid",
      gridSize = gridSize,
      nObservations = nrow(U),
      smooth = isTRUE(smooth)
    ),
    class = "concentration3d"
  )
}

# Randomly choose which points to draw
#
# A scatter plot with thousands of points can become too cluttered to
# read, so the plotting functions let the user draw only a random subset
# (via `maximumPoints`). This function does that selection.
#
# It is applied after `prepare3d()` has estimated the concentration
# index using *all* the data, so subsampling only affects what is drawn,
# not the estimate: every observation, including those not drawn, still
# counts as a neighbour when the concentration of the other points is
# computed. Each point's concentration value and colour are the same
# whether or not the plot is subsampled.
#
# Points are chosen uniformly at random without replacement; they are not
# favoured by concentration or by anything else. The seed makes the same
# subset appear each time the plot is drawn. The user's own random-number
# state is saved first and put back afterwards, so drawing a plot does not
# change the random numbers they get next.
#
# @param prepared A `"concentration3d"` object from `prepare3d()`.
# @param maximumPoints The largest number of points to draw. If the data
#   have more rows than this, that many are chosen at random. If `NULL`,
#   no subsampling is done and every point is drawn.
# @param seed Random seed for choosing the subset, so the plot is
#   reproducible.
# @return `prepared`, with its `data` reduced to the chosen points if
#   subsampling was applied.

.displaySample <- function(prepared, maximumPoints, seed = 123) {
  if (is.null(maximumPoints)) return(prepared)
  if (!is.numeric(maximumPoints) || length(maximumPoints) != 1L ||
      is.na(maximumPoints) || maximumPoints < 1) {
    stop("`maximumPoints` must be NULL or a single number of at least 1.",
         call. = FALSE)
  }
  maximumPoints <- as.integer(maximumPoints)
  if (nrow(prepared$data) <= maximumPoints) return(prepared)

  # Remember the user's random-number state and restore it on exit.
  hadSeed <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  if (hadSeed) {
    oldSeed <- get(".Random.seed", envir = globalenv(), inherits = FALSE)
  }
  on.exit(
    if (hadSeed) {
      assign(".Random.seed", oldSeed, envir = globalenv())
    } else {
      rm(".Random.seed", envir = globalenv())
    },
    add = TRUE
  )

  set.seed(seed)
  selected <- sample.int(nrow(prepared$data), maximumPoints)
  prepared$data <- prepared$data[selected, , drop = FALSE]
  prepared
}

# Convert scores in `[0, 1]` to colours on a blue-to-red scale
#
# Used by `plotConcentration3d()` and by the 3D branch of
# `plotRankColour()`. A score of 0 is blue, 1 is red, and 0.5 is
# `midColour` (`"whitesmoke"` by default, the same middle colour as in all
# the other plots here); scores in between are blended smoothly.
#
# @param score Numeric vector with values in `[0, 1]`.
# @param alpha Transparency, from 0 (invisible) to 1 (opaque), passed to
#   `grDevices::adjustcolor()`.
# @param midColour Colour name used for a score of 0.5.
# @return A character vector of colours, the same length as `score`.

.colourFromScore <- function(score, alpha = 1, midColour = "whitesmoke") {
  colourFunction <- grDevices::colorRamp(c("blue", midColour, "red"))
  rgbValues <- colourFunction(score)
  colours <- grDevices::rgb(
    rgbValues[, 1], rgbValues[, 2], rgbValues[, 3],
    maxColorValue = 255
  )
  grDevices::adjustcolor(colours, alpha.f = alpha)
}

# Axis label such as F-hat(name), as a plotmath expression
#
# `graphics::text()` can draw this on any device. The alternative of a
# plain string with a combining hat (`"F\u0302(name)"`) is not drawn
# correctly by `text()` on some devices (the accent is lost, with a
# "conversion failure" warning), so the static 3D plots use this instead.
#
# @param name A character string, the variable name.
# @return An expression.
.hatLabel <- function(name) {
  bquote(hat(F) * "(" * .(name) * ")")
}

# Draw the three axis labels of a `persp()` plot
#
# `graphics::persp()` cannot draw plotmath expressions in its own axis
# labels (it prints them as raw text, e.g. "hat(F)"), and it places its
# labels so close to the tick numbers that they can overlap them. So the
# plots call `persp()` with empty labels and this function writes the
# labels itself with `graphics::text()`. Each label is placed just outside
# the box edge that carries the corresponding axis ticks (the bottom edge
# nearest the viewer for x and y, the left-most vertical edge for z), and
# is rotated to run parallel to that edge.
#
# The distance between the edge and the label is `baseLines` lines of
# text plus `edgeFraction` times the on-screen length of the edge. The
# first part clears the tick numbers, whose size is fixed by the text size;
# the second part grows with the plot, because `persp()` puts the tick
# numbers further from the box on a larger plot.
#
# @param pmat The projection matrix returned by `graphics::persp()`.
# @param labels A list of three labels (expressions or strings), for the
#   x, y and z axes in that order.
# @param baseLines,edgeFraction See above.
# @param cex Text size.
# @return Nothing; called for its side effect of drawing on the open plot.
.drawAxisLabels <- function(
    pmat, labels, baseLines = 1.5, edgeFraction = 0.12, cex = 1) {
  # Screen position and depth of a point of the unit cube.
  project <- function(point) {
    p <- c(point, 1) %*% pmat
    c(x = p[1] / p[4], y = p[2] / p[4], depth = p[3] / p[4])
  }
  usr <- graphics::par("usr")
  pin <- graphics::par("pin")
  toInches <- function(v) c(
    (v[1] - usr[1]) / (usr[2] - usr[1]) * pin[1],
    (v[2] - usr[3]) / (usr[4] - usr[3]) * pin[2]
  )
  fromInches <- function(v) c(
    usr[1] + v[1] / pin[1] * (usr[2] - usr[1]),
    usr[3] + v[2] / pin[2] * (usr[4] - usr[3])
  )
  boxCentre <- toInches(project(c(0.5, 0.5, 0.5))[1:2])
  lineHeight <- graphics::par("cin")[2]  # height of one line of text, inches

  # Write `label` beside the box edge running from corner `a` to corner `b`.
  placeLabel <- function(a, b, label) {
    start <- toInches(project(a)[1:2])
    end <- toInches(project(b)[1:2])
    middle <- (start + end) / 2
    direction <- end - start
    angle <- atan2(direction[2], direction[1]) * 180 / pi
    if (angle > 90) angle <- angle - 180
    if (angle < -90) angle <- angle + 180
    # Unit vector perpendicular to the edge, pointing away from the box.
    normal <- c(-direction[2], direction[1]) / sqrt(sum(direction^2))
    if (sum(normal * (middle - boxCentre)) < 0) normal <- -normal
    gap <- baseLines * lineHeight + edgeFraction * sqrt(sum(direction^2))
    position <- fromInches(middle + gap * normal)
    graphics::text(
      position[1], position[2],
      labels = label, srt = angle, cex = cex, xpd = NA
    )
  }
  edgeDepth <- function(edge) {
    (project(edge[[1]])["depth"] + project(edge[[2]])["depth"]) / 2
  }
  nearest <- function(edges) {
    edges[[which.max(vapply(edges, edgeDepth, numeric(1)))]]
  }

  # x and y: the bottom edge (z = 0) nearest the viewer.
  xEdge <- nearest(list(
    list(c(0, 0, 0), c(1, 0, 0)), list(c(0, 1, 0), c(1, 1, 0))
  ))
  yEdge <- nearest(list(
    list(c(0, 0, 0), c(0, 1, 0)), list(c(1, 0, 0), c(1, 1, 0))
  ))
  # z: the vertical edge that appears left-most on screen.
  zEdges <- list(
    list(c(0, 0, 0), c(0, 0, 1)), list(c(1, 0, 0), c(1, 0, 1)),
    list(c(0, 1, 0), c(0, 1, 1)), list(c(1, 1, 0), c(1, 1, 1))
  )
  zEdge <- zEdges[[which.min(vapply(
    zEdges, function(e) project(c(e[[1]][1:2], 0.5))["x"], numeric(1)
  ))]]

  placeLabel(xEdge[[1]], xEdge[[2]], labels[[1]])
  placeLabel(yEdge[[1]], yEdge[[2]], labels[[2]])
  placeLabel(zEdge[[1]], zEdge[[2]], labels[[3]])
}

# Width, in inches, of the right margin needed for a colour bar
#
# Called before the plot is drawn, to set the right margin so that the
# colour bar fits next to the plot box instead of overlapping it. Text
# widths are approximate here (they are measured exactly when the bar is
# drawn), so a little extra room is included.
#
# @param titleText The bar's title as plain text (for an expression title,
#   a plain-text version of it, such as `"F(name)"`), only used to
#   estimate the width. Line breaks are allowed.
# @param tickLabels The bar's tick labels, as given to `.drawColourBar()`.
# @return A width in inches.
.colourBarMarginInches <- function(titleText, tickLabels, cex = 0.8) {
  textWidth <- function(text) {
    lines <- strsplit(text, "\n", fixed = TRUE)[[1]]
    max(nchar(lines), 1) * graphics::par("cin")[1] * cex * 1.05
  }
  barWidth <- 0.18
  0.15 + max(barWidth + 0.13 + textWidth(tickLabels), textWidth(titleText)) + 0.1
}

# Draw a vertical colour bar next to a `persp()` plot
#
# The base-R counterpart of the colour bar in the interactive plots: a
# vertical blue-to-red gradient with a title above it and labelled ticks
# beside it. It is drawn in the right margin, so the margin must have been
# widened with `.colourBarMarginInches()` before the plot was drawn.
#
# @param title The bar's title (a string, which may contain a line break,
#   or an expression).
# @param tickValues Positions of the ticks, as scores in `[0, 1]`.
# @param tickLabels Labels for the ticks, the same length as `tickValues`.
# @return Nothing; called for its side effect of drawing on the open plot.
.drawColourBar <- function(title, tickValues, tickLabels) {
  cex <- 0.8
  barWidth <- 0.18
  labelWidth <- max(graphics::strwidth(tickLabels, units = "inches", cex = cex))
  titleWidth <- graphics::strwidth(title, units = "inches", cex = cex)

  # The bar sits against the right edge of the figure, centred vertically
  # on the plot region. Everything is worked out in inches, then converted
  # to plot coordinates.
  top <- graphics::grconvertY(1, "npc", "inches")
  bottom <- graphics::grconvertY(0, "npc", "inches")
  figureRight <- graphics::grconvertX(1, "nfc", "inches")
  barRight <- figureRight - 0.1 - max(labelWidth + 0.08, titleWidth - barWidth)
  barLeft <- barRight - barWidth
  barHeight <- min(2.5, 0.6 * (top - bottom))
  barTop <- (top + bottom) / 2 + barHeight / 2
  barBottom <- barTop - barHeight
  toX <- function(v) graphics::grconvertX(v, "inches", "user")
  toY <- function(v) graphics::grconvertY(v, "inches", "user")

  # The gradient: many thin strips, slightly overlapping so that no gaps
  # show between them.
  steps <- 100
  edges <- seq(barBottom, barTop, length.out = steps + 1)
  stripColours <- .colourFromScore((seq_len(steps) - 0.5) / steps)
  graphics::rect(
    toX(barLeft), toY(edges[-(steps + 1)] - 0.002),
    toX(barRight), toY(edges[-1] + 0.002),
    col = stripColours, border = NA, xpd = NA
  )
  graphics::rect(
    toX(barLeft), toY(barBottom), toX(barRight), toY(barTop),
    border = "grey40", xpd = NA
  )

  tickY <- barBottom + tickValues * barHeight
  graphics::segments(
    toX(barRight), toY(tickY), toX(barRight + 0.05), toY(tickY),
    col = "grey40", xpd = NA
  )
  graphics::text(
    toX(barRight + 0.08), toY(tickY), tickLabels,
    adj = c(0, 0.5), cex = cex, xpd = NA
  )
  graphics::text(
    toX(barLeft), toY(barTop + 0.12), title,
    adj = c(0, 0), cex = cex, xpd = NA
  )
}

# Static 3D concentration-index plot
#
# Colours a 3D scatter of `var1`,`var2`,`var3` by the concentration
# index (blue = sparser than independence, whitesmoke =
# independence, red = denser) via `prepare3d()` + base-R
# `graphics::persp()`. Every call recomputes the concentration index
# from scratch (no way to pass in an object you have already prepared
# with `prepare3d()`);
# call `prepare3d()` yourself first if you want the raw data without
# plotting, or want to inspect it between plot calls.
#
# @inheritParams prepare3d
# @param maximumPoints If the prepared data has more rows than this, a
#   random subsample is plotted instead (for responsiveness). `NULL`
#   (default) disables subsampling -- every point is always shown.
# @param seed Random seed for the subsample (only relevant if
#   `maximumPoints` is set). It only decides which points are drawn; your
#   own random-number state is left as it was.
# @param pointSize Marker size (`cex`). If `NULL` (default), uses `0.4`.
# @param pointAlpha Point transparency, in `[0,1]`.
# @param theta,phi Viewing angles, passed to `graphics::persp()`.
# @param showLegend If `TRUE` (default), draw a colour bar beside the plot.
# @param sizeByConcentration If `TRUE`, marker size is scaled by each
#   point's `sphereSize` (only present for `method = "grid"` results).
#   Defaults to `TRUE` for grid results, `FALSE` otherwise.
# @param minimumSizeFraction When `sizeByConcentration = TRUE`, the
#   smallest a marker can shrink to, as a fraction of `pointSize` --
#   without this floor, the sparsest grid cells would shrink to a
#   literally invisible zero-size marker, indistinguishable from a
#   location that was never evaluated at all.
# @return Invisibly, a list with the projection matrix, projected point
#   coordinates, the plotted data, `radius`, and `colourScale` --
#   primarily useful for adding further annotations with
#   `graphics::points()`/`graphics::trans3d()`.
plotConcentration3d <- function(
    data,
    var1,
    var2,
    var3,
    method = c("concentration", "grid"),
    radius = NULL,
    colourScale = c("absolute", "relative"),
    bound = c("comonotonic", "theoretical"),
    gridSize = 8L,
    smooth = TRUE,
    maximumPoints = NULL,
    seed = 123,
    pointSize = NULL,
    pointAlpha = 0.85,
    theta = 35,
    phi = 25,
    showLegend = TRUE,
    sizeByConcentration = NULL,
    minimumSizeFraction = 0.15) {
  method <- match.arg(method)
  colourScale <- match.arg(colourScale)
  bound <- match.arg(bound)

  prepared <- prepare3d(
    data, var1, var2, var3,
    method = method, radius = radius, colourScale = colourScale, bound = bound,
    gridSize = gridSize, smooth = smooth
  )
  if (is.null(sizeByConcentration)) {
    sizeByConcentration <- identical(method, "grid")
  }
  prepared <- .displaySample(prepared, maximumPoints, seed)
  plotData <- prepared$data

  if (is.null(pointSize)) pointSize <- 0.4

  xLabel <- .hatLabel(var1)
  yLabel <- .hatLabel(var2)
  zLabel <- .hatLabel(var3)

  pointColours <- .colourFromScore(
    plotData$colourScore, alpha = pointAlpha
  )
  displaySize <- rep(pointSize, nrow(plotData))
  if (isTRUE(sizeByConcentration) && "sphereSize" %in% names(plotData)) {
    displaySize <- pointSize * pmax(
      minimumSizeFraction, plotData$sphereSize
    )
  }

  # Save the user's current graphics settings and restore them when the
  # function exits, so plotting here doesn't change how later plots look.
  oldPar <- graphics::par(no.readonly = TRUE)
  on.exit(graphics::par(oldPar), add = TRUE)

  # Margins (bottom, left, top, right), in lines of text, then the right
  # margin is set again in inches to leave room for the colour bar, which
  # is drawn beside the plot box. `xpd = NA` allows drawing outside the
  # plot region, which the colour bar and the axis labels need.
  colourBarTitle <- paste0("Concentration\n", prepared$colourScale)
  colourBarTicks <- c("Low", "Independence", "High")
  graphics::par(mar = c(4, 4, 2, 1), xpd = NA)
  if (showLegend) {
    margins <- graphics::par("mai")
    margins[4] <- .colourBarMarginInches(colourBarTitle, colourBarTicks)
    graphics::par(mai = margins)
  }

  projectionMatrix <- graphics::persp(
    x = c(0, 1),
    y = c(0, 1),
    z = matrix(NA_real_, nrow = 2, ncol = 2),
    xlim = c(0, 1),
    ylim = c(0, 1),
    zlim = c(0, 1),
    theta = theta,
    phi = phi,
    xlab = "",
    ylab = "",
    zlab = "",
    ticktype = "detailed",
    box = TRUE,
    col = NA,
    border = NA
  )

  projectedPoints <- grDevices::trans3d(
    x = plotData$x,
    y = plotData$y,
    z = plotData$z,
    pmat = projectionMatrix
  )
  graphics::points(
    projectedPoints$x,
    projectedPoints$y,
    pch = 16,
    cex = displaySize,
    col = pointColours
  )

  .drawAxisLabels(projectionMatrix, list(xLabel, yLabel, zLabel))
  if (showLegend) {
    .drawColourBar(colourBarTitle, c(0, 0.5, 1), colourBarTicks)
  }

  invisible(list(
    projectionMatrix = projectionMatrix,
    projectedPoints = projectedPoints,
    data = plotData,
    radius = prepared$radius,
    colourScale = prepared$colourScale
  ))
}

# Interactive 3D concentration-index plot
#
# Interactive (plotly) counterpart to `plotConcentration3d()`. It is a
# separate function, not an `interactive =` argument of
# `plotConcentration3d()`, so that the return value is always a plotly
# widget (which can be modified with `plotly::layout()` and so on), instead
# of sometimes a widget and sometimes the invisible list that `persp()`
# plots return. The rank-colour plots follow the same convention:
# `plotRankColour()` (static) and `plotRankColourInteractive()`
# (interactive).
#
# @inheritParams plotConcentration3d
# @param pointSize Marker size. Default `2.5`.
# @param pointOpacity Marker opacity, in `[0,1]`. If `NULL` (default),
#   uses `0.85` for grid results, `0.4` otherwise.
# @return A `plotly` htmlwidget.
plotConcentration3dInteractive <- function(
    data,
    var1,
    var2,
    var3,
    method = c("concentration", "grid"),
    radius = NULL,
    colourScale = c("absolute", "relative"),
    bound = c("comonotonic", "theoretical"),
    gridSize = 8L,
    smooth = TRUE,
    maximumPoints = NULL,
    seed = 123,
    pointSize = 2.5,
    pointOpacity = NULL,
    sizeByConcentration = NULL,
    minimumSizeFraction = 0.15) {
  method <- match.arg(method)
  colourScale <- match.arg(colourScale)
  bound <- match.arg(bound)

  prepared <- prepare3d(
    data, var1, var2, var3,
    method = method, radius = radius, colourScale = colourScale, bound = bound,
    gridSize = gridSize, smooth = smooth
  )
  if (is.null(sizeByConcentration)) {
    sizeByConcentration <- identical(method, "grid")
  }
  prepared <- .displaySample(prepared, maximumPoints, seed)
  plotData <- prepared$data

  if (is.null(pointOpacity)) {
    pointOpacity <- if (identical(method, "grid")) 0.85 else 0.4
  }

  xLabel <- paste0("F̂(", var1, ")")
  yLabel <- paste0("F̂(", var2, ")")
  zLabel <- paste0("F̂(", var3, ")")

  if (identical(method, "grid")) {
    plotData$hoverText <- paste0(
      "Grid centre: (", round(plotData$x, 3), ", ",
      round(plotData$y, 3), ", ", round(plotData$z, 3), ")",
      "<br><br>Observed neighbours: ", plotData$neighbourCount,
      "<br>Inside ratio: ", round(plotData$insideRatio, 3),
      "<br>Concentration: ",
      round(plotData$concentration, 4),
      "<br>Colour score: ", round(plotData$colourScore, 3)
    )
  } else {
    plotData$hoverText <- paste0(
      var1, ": ", round(plotData$originalX, 4),
      "<br>", var2, ": ", round(plotData$originalY, 4),
      "<br>", var3, ": ", round(plotData$originalZ, 4),
      "<br><br>Neighbours: ", plotData$neighbourCount,
      "<br>Inside ratio: ", round(plotData$insideRatio, 3),
      "<br>Concentration: ",
      round(plotData$concentration, 4),
      "<br>Colour score: ", round(plotData$colourScore, 3)
    )
  }

  if (isTRUE(sizeByConcentration) && "sphereSize" %in% names(plotData)) {
    plotData$displaySize <- pointSize * pmax(
      minimumSizeFraction, plotData$sphereSize
    )
  } else {
    plotData$displaySize <- pointSize
  }

  plot <- plotly::plot_ly(
    data = plotData,
    x = ~x,
    y = ~y,
    z = ~z,
    type = "scatter3d",
    mode = "markers",
    text = ~hoverText,
    hoverinfo = "text",
    marker = list(
      size = ~displaySize,
      opacity = pointOpacity,
      color = ~colourScore,
      cmin = 0,
      cmax = 1,
      colorscale = list(
        c(0, "blue"),
        c(0.5, "whitesmoke"),
        c(1, "red")
      ),
      line = list(width = 0),
      showscale = TRUE,
      colorbar = list(
        title = paste0("Concentration<br>", prepared$colourScale),
        tickvals = c(0, 0.5, 1),
        ticktext = c("Low", "Independence", "High")
      )
    )
  )

  plotly::layout(
    plot,
    scene = list(
      xaxis = list(title = xLabel, range = c(0, 1)),
      yaxis = list(title = yLabel, range = c(0, 1)),
      zaxis = list(title = zLabel, range = c(0, 1)),
      aspectmode = "cube"
    ),
    margin = list(l = 0, r = 80, b = 0, t = 20)
  )
}


# ------------------------------------------------------------
# Rank-colour scatterplot
#
# A scatterplot of rank-transformed variables, with each point coloured
# by the rank of one further variable. The length of `vars` decides the
# type of plot:
#   * two variables in `vars`   -> a 2D scatterplot (Boglioni Beaulieu
#     2023, Sec. 3.3.1)
#   * three variables in `vars` -> a 3D scatterplot (Sec. 3.3.3)
# `varColour` is the name of the variable whose values are represented by
# the points' colours on the scatterplot. It is always a variable in
# addition to those in `vars`: the third variable in the 2D case, the
# fourth in the 3D case.
#
# This is different from the concentration plots (`prepare3d()`,
# `plotConcentration3d()` and `plotConcentration3dInteractive()`). Those
# colour each point by how densely its neighbours are packed, whereas
# here the colour is simply the rank of `varColour`.
# ------------------------------------------------------------

# @param data A data.frame. Rows with a missing value in any of the
#   columns in `vars` or in `varColour` are dropped, with a warning.
# @param vars A character vector of length 2 or 3: the column names of the
#   variables plotted on the x and y axes (and on the z axis, if there are
#   three).
# @param varColour Column name (character) of the variable whose values
#   are used to colour the scatterplot points.
# @param theta,phi Viewing angles (3D only), passed to
#   `graphics::persp()`.
# @param pointSize Marker size. If `NULL` (default), uses `1.5` for 2D and
#   `0.8` for 3D.
# @param pointAlpha Point transparency, in `[0,1]` (3D only).
# @param showLegend 3D only: if `TRUE` (default), draw a colour bar beside
#   the plot.
# @return For two variables in `vars`, a `ggplot` object. For three, the
#   function returns invisibly a list with the projection matrix, the
#   projected point coordinates and the point colours. The return types
#   differ because the two cases use different graphics systems (ggplot2
#   and base `persp()`).
plotRankColour <- function(
  data,
  vars,
  varColour,
  theta = 35,
  phi = 25,
  pointSize = NULL,
  pointAlpha = 0.8,
  showLegend = TRUE
) {
  if (!length(vars) %in% c(2L, 3L)) {
    stop("`vars` must have length 2 (2D) or 3 (3D).")
  }
  data <- .usableRows(data, c(vars, varColour))

  empCdfs <- lapply(vars, function(v) stats::ecdf(data[[v]])(data[[v]]))
  empCdfColour <- stats::ecdf(data[[varColour]])(data[[varColour]])
  colourLabel <- bquote(hat(F)(.(as.name(varColour))))

  if (length(vars) == 2L) {
    plotData <- data.frame(
      var1 = empCdfs[[1]], var2 = empCdfs[[2]], colourRank = empCdfColour
    )
    xLabel <- bquote(hat(F)(.(as.name(vars[1]))))
    yLabel <- bquote(hat(F)(.(as.name(vars[2]))))

    p <- ggplot(
      plotData,
      aes(x = var1, y = var2, colour = colourRank)
    ) +
      geom_point(size = if (is.null(pointSize)) 1.5 else pointSize) +
      scale_colour_gradient2(
        low = "blue", mid = "whitesmoke", high = "red",
        midpoint = 0.5, limits = c(0, 1)
      ) +
      coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
      labs(x = xLabel, y = yLabel, colour = colourLabel) +
      theme_minimal()

    return(p)
  }

  # 3D case: base-R persp, mirrors plotConcentration3d()'s plotting machinery.
  xLabel <- .hatLabel(vars[1])
  yLabel <- .hatLabel(vars[2])
  zLabel <- .hatLabel(vars[3])

  pointColours <- .colourFromScore(empCdfColour, alpha = pointAlpha)

  # Save and restore the user's graphics settings, and leave room in the
  # right margin for the colour bar (same setup as `plotConcentration3d()`).
  oldPar <- graphics::par(no.readonly = TRUE)
  on.exit(graphics::par(oldPar), add = TRUE)
  colourBarTitle <- .hatLabel(varColour)
  colourBarTicks <- c("0", "0.2", "0.4", "0.6", "0.8", "1")
  graphics::par(mar = c(4, 4, 2, 1), xpd = NA)
  if (showLegend) {
    margins <- graphics::par("mai")
    margins[4] <- .colourBarMarginInches(
      paste0("F(", varColour, ")"), colourBarTicks
    )
    graphics::par(mai = margins)
  }

  projectionMatrix <- graphics::persp(
    x = c(0, 1),
    y = c(0, 1),
    z = matrix(NA_real_, nrow = 2, ncol = 2),
    xlim = c(0, 1), ylim = c(0, 1), zlim = c(0, 1),
    theta = theta, phi = phi,
    xlab = "", ylab = "", zlab = "",
    ticktype = "detailed", box = TRUE, col = NA, border = NA
  )

  projectedPoints <- grDevices::trans3d(
    x = empCdfs[[1]], y = empCdfs[[2]], z = empCdfs[[3]],
    pmat = projectionMatrix
  )
  graphics::points(
    projectedPoints$x, projectedPoints$y,
    pch = 16, cex = if (is.null(pointSize)) 0.8 else pointSize,
    col = pointColours
  )

  .drawAxisLabels(projectionMatrix, list(xLabel, yLabel, zLabel))
  if (showLegend) {
    .drawColourBar(
      colourBarTitle, c(0, 0.2, 0.4, 0.6, 0.8, 1), colourBarTicks
    )
  }

  invisible(list(
    projectionMatrix = projectionMatrix,
    projectedPoints = projectedPoints,
    colours = pointColours
  ))
}

# Colour-coded scatterplot (2D or 3D, interactive)
#
# Interactive (plotly) version of `plotRankColour()`. With two variables
# in `vars` it draws a 2D scatterplot, with three a 3D scatterplot. In both
# cases the points are coloured by the rank of `varColour`. Hovering over a
# point shows its rank (empirical-CDF value, rounded to 3 decimals) for each
# variable in `vars` and for `varColour`.
#
# @inheritParams plotRankColour
# @param pointSize Marker size. Default `6`.
# @param pointOpacity Marker opacity, in `[0,1]`.
# @return A `plotly` htmlwidget (same return type regardless of
#   `length(vars)`).
plotRankColourInteractive <- function(
  data,
  vars,
  varColour,
  pointSize = 6,
  pointOpacity = 0.8
) {
  if (!length(vars) %in% c(2L, 3L)) {
    stop("`vars` must have length 2 (2D) or 3 (3D).")
  }
  data <- .usableRows(data, c(vars, varColour))

  empCdfs <- lapply(vars, function(v) stats::ecdf(data[[v]])(data[[v]]))
  empCdfColour <- stats::ecdf(data[[varColour]])(data[[varColour]])

  plotData <- as.data.frame(stats::setNames(
    empCdfs, paste0("var", seq_along(vars))
  ))
  plotData$colourRank <- empCdfColour

  axisLabels <- paste0("F̂(", vars, ")")
  colourLabel <- paste0("F̂(", varColour, ")")

  marker <- list(
    size = pointSize,
    opacity = pointOpacity,
    color = ~colourRank,
    cmin = 0,
    cmax = 1,
    colorscale = list(c(0, "blue"), c(0.5, "whitesmoke"), c(1, "red")),
    showscale = TRUE,
    colorbar = list(title = colourLabel)
  )

  if (length(vars) == 2L) {
    plotData$hoverText <- paste0(
      axisLabels[1], ": ", round(plotData$var1, 3),
      "<br>", axisLabels[2], ": ", round(plotData$var2, 3),
      "<br>", colourLabel, ": ", round(plotData$colourRank, 3)
    )

    plot <- plotly::plot_ly(
      data = plotData,
      x = ~var1, y = ~var2,
      type = "scatter", mode = "markers",
      text = ~hoverText, hoverinfo = "text",
      marker = marker
    )

    return(plotly::layout(
      plot,
      xaxis = list(title = axisLabels[1], range = c(0, 1)),
      yaxis = list(
        title = axisLabels[2], range = c(0, 1),
        scaleanchor = "x", scaleratio = 1
      )
    ))
  }

  plotData$hoverText <- paste0(
    axisLabels[1], ": ", round(plotData$var1, 3),
    "<br>", axisLabels[2], ": ", round(plotData$var2, 3),
    "<br>", axisLabels[3], ": ", round(plotData$var3, 3),
    "<br>", colourLabel, ": ", round(plotData$colourRank, 3)
  )

  plot <- plotly::plot_ly(
    data = plotData,
    x = ~var1, y = ~var2, z = ~var3,
    type = "scatter3d", mode = "markers",
    text = ~hoverText, hoverinfo = "text",
    marker = marker
  )

  plotly::layout(
    plot,
    scene = list(
      xaxis = list(title = axisLabels[1], range = c(0, 1)),
      yaxis = list(title = axisLabels[2], range = c(0, 1)),
      zaxis = list(title = axisLabels[3], range = c(0, 1)),
      aspectmode = "cube"
    ),
    margin = list(l = 0, r = 80, b = 0, t = 20)
  )
}
