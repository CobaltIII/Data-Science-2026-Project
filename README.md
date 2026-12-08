# Prophet and Loss

This repository contains the midterm and endterm work for the CSE558 Data Science project. Both parts use the CFPB's 2017 New York HMDA mortgage application data to study loan decisions and racial disparities.

## Project parts

- [Midterm](midsem/README.md) prepares and explores the HMDA data. It creates a 70/30 exploration/confirmation split, summarizes patterns with figures, and runs four hypothesis tests on the confirmation set.
- [Endterm](endsem/README.md) builds on the prepared data to predict denials and compare full-data modeling with three row-sampling strategies: uniform sampling, ridge leverage sampling, and a sensitivity-based coreset. It evaluates model quality, parameter recovery, and computation time.

The midterm is the data-preparation and statistical-inference stage; the endterm is the predictive-modeling and sampling-efficiency stage. See each part's README for its workflow and requirements.
