if (!require("tidyverse")) install.packages("tidyverse")
if (!require("caret")) install.packages("caret")
if (!require("randomForest")) install.packages("randomForest")
if (!require("pROC")) install.packages("pROC")

library(tidyverse)
library(caret)
library(randomForest)
library(pROC)

set.seed(20260318)

hotels_raw <- read.csv("hotels.csv")

hotels_processed <- hotels_raw %>%
  mutate(
    is_canceled = factor(is_canceled, levels = c(0, 1), labels = c("No", "Yes")),
    deposit_type = as.factor(deposit_type),
    customer_type = as.factor(customer_type),
    market_segment = as.factor(market_segment),
    meal = as.factor(meal)
  ) %>%
  select(is_canceled, lead_time, adr, deposit_type, 
         total_of_special_requests, required_car_parking_spaces, 
         customer_type, previous_cancellations) %>%
  drop_na()

train_control <- trainControl(
  method = "cv", 
  number = 5, 
  classProbs = TRUE, 
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)

message("training")
rf_fit <- train(
  is_canceled ~ ., 
  data = hotels_processed, 
  method = "rf",
  trControl = train_control,
  metric = "ROC",
  importance = TRUE,
  ntree = 100  
)

print(rf_fit)

importance <- varImp(rf_fit)
print(importance)
plot(importance, main = "Feature Importance for Cancellations")

eval_results <- rf_fit$pred
roc_obj <- roc(eval_results$obs, eval_results$Yes)
plot(roc_obj, col = "blue", main = paste("ROC Curve (AUC =", round(auc(roc_obj), 3), ")"))