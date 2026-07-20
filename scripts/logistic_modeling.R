library(tidyverse)

# This script is the runnable version of reports/model_comparison.qmd.
# Run it from the project root with:
# Rscript scripts/logistic_modeling.R

set.seed(2026)

# Read the Kaggle data.
train_raw <- read_csv("data/train.csv", show_col_types = FALSE)
test_raw <- read_csv("data/test.csv", show_col_types = FALSE)

# Extract simple social titles from names such as "Braund, Mr. Owen Harris".
extract_title <- function(name) {
  after_comma <- str_split_fixed(name, ", ", 2)[, 2]
  title <- str_split_fixed(after_comma, fixed("."), 2)[, 1]

  case_when(
    title == "Mr" ~ "Mr",
    title == "Mrs" ~ "Mrs",
    title == "Miss" ~ "Miss",
    title == "Master" ~ "Master",
    TRUE ~ "Rare"
  )
}

# Apply the same cleaning and feature engineering to train, validation, and test.
prepare_titanic_data <- function(data, age_median, fare_median) {
  data %>%
    mutate(
      Age = if_else(is.na(Age), age_median, Age),
      Fare = if_else(is.na(Fare), fare_median, Fare),
      Sex = factor(Sex),
      Pclass = factor(Pclass),
      FamilySize = SibSp + Parch + 1,
      IsAlone = factor(if_else(FamilySize == 1, "Alone", "With family")),
      HasCabin = factor(if_else(is.na(Cabin), "No cabin", "Has cabin")),
      Title = factor(
        extract_title(Name),
        levels = c("Mr", "Mrs", "Miss", "Master", "Rare")
      )
    )
}

# Make a stratified train/validation split so both sets have similar survival rates.
analysis_ids <- train_raw %>%
  group_by(Survived) %>%
  slice_sample(prop = 0.8) %>%
  ungroup() %>%
  pull(PassengerId)

analysis_train_raw <- train_raw %>%
  filter(PassengerId %in% analysis_ids)

validation_raw <- train_raw %>%
  filter(!PassengerId %in% analysis_ids)

# Use only the analysis split to compute imputation values for validation.
validation_age_median <- median(analysis_train_raw$Age, na.rm = TRUE)
validation_fare_median <- median(analysis_train_raw$Fare, na.rm = TRUE)

analysis_train <- prepare_titanic_data(
  analysis_train_raw,
  age_median = validation_age_median,
  fare_median = validation_fare_median
)

validation <- prepare_titanic_data(
  validation_raw,
  age_median = validation_age_median,
  fare_median = validation_fare_median
)

validation_accuracy <- function(model, validation_data) {
  predicted_probability <- predict(model, newdata = validation_data, type = "response")
  predicted_class <- if_else(predicted_probability >= 0.5, 1, 0)

  mean(predicted_class == validation_data$Survived)
}

formula_text <- function(formula) {
  paste(deparse(formula), collapse = " ")
}

# Compare interpretable logistic regression models.
baseline_formula <- Survived ~ Sex + Pclass + Age + Fare

engineered_formula <- Survived ~ Sex + Pclass + Age + Fare +
  FamilySize + IsAlone + HasCabin + Title

interaction_formula <- Survived ~ Sex * Pclass + Sex * Age +
  Fare + FamilySize + IsAlone + HasCabin + Title

baseline_model <- glm(baseline_formula, data = analysis_train, family = "binomial")
engineered_model <- glm(engineered_formula, data = analysis_train, family = "binomial")
interaction_model <- glm(interaction_formula, data = analysis_train, family = "binomial")

model_comparison <- tibble(
  model = c(
    "Baseline logistic regression",
    "Logistic regression + engineered features",
    "Logistic regression + engineered features + interactions"
  ),
  formula = c(
    formula_text(baseline_formula),
    formula_text(engineered_formula),
    formula_text(interaction_formula)
  ),
  validation_accuracy = c(
    validation_accuracy(baseline_model, validation),
    validation_accuracy(engineered_model, validation),
    validation_accuracy(interaction_model, validation)
  )
) %>%
  arrange(desc(validation_accuracy))

print(model_comparison)

# Refit the best validation formula on all labeled training data.
best_model_name <- model_comparison$model[1]

best_formula <- if (best_model_name == "Baseline logistic regression") {
  baseline_formula
} else if (best_model_name == "Logistic regression + engineered features") {
  engineered_formula
} else {
  interaction_formula
}

full_age_median <- median(train_raw$Age, na.rm = TRUE)
full_fare_median <- median(train_raw$Fare, na.rm = TRUE)

train_final <- prepare_titanic_data(
  train_raw,
  age_median = full_age_median,
  fare_median = full_fare_median
)

test_final <- prepare_titanic_data(
  test_raw,
  age_median = full_age_median,
  fare_median = full_fare_median
)

final_model <- glm(best_formula, data = train_final, family = "binomial")

test_predicted_probability <- predict(final_model, newdata = test_final, type = "response")

submission_v2 <- tibble(
  PassengerId = test_raw$PassengerId,
  Survived = if_else(test_predicted_probability >= 0.5, 1, 0)
)

write_csv(submission_v2, "outputs/submission_v2.csv")

message("Selected model: ", best_model_name)
message("Wrote outputs/submission_v2.csv")
