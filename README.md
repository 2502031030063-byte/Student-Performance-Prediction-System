# Student Performance Prediction System

A Machine Learning web application built with **Python**, **Scikit-learn**, **Pandas**, **Plotly**, **Seaborn**, and **Streamlit** to predict student final exam performance and analyze key academic factors.

## Project Overview

The **Student Performance Prediction System** predicts a student's final exam score (`0–100`), expected letter grade (`A`–`F`), and `Pass` / `Fail` status from academic, behavioral, and demographic inputs. It also provides interactive Exploratory Data Analysis (EDA) visualizations and comparative regression model evaluation.

## Repository Contents

| File | Description |
| :--- | :--- |
| `app.py` | Complete Streamlit application source code (data loading, ML pipeline, visualizations, and prediction UI). |
| `student_performance_dataset.csv` | Dataset of 1,000 student records and 12 features/targets used for training and evaluation. |
| `requirements.txt` | Python dependencies required to run the project. |
| `Student_Performance_Prediction_Report.pdf` | Project report PDF with overview, model metrics, and screenshots of the working UI and outputs. |

## Dataset Features

- **Numerical Features:** `Study_Hours_Per_Week`, `Attendance_Percentage`, `Previous_Score`, `Sleep_Hours_Per_Night`, `Tutoring_Sessions_Per_Month`
- **Categorical Features:** `Extracurricular_Activities` (`Yes`/`No`), `Internet_Access` (`Yes`/`No`), `Parental_Education` (`High School`, `Bachelor's`, `Master's`, `PhD`)
- **Targets:** `Final_Score`, `Performance_Grade`, `Pass_Fail`

## Model Evaluation Results (80/20 Train-Test Split)

| Model | R² Score | MAE | RMSE |
| :--- | :---: | :---: | :---: |
| **Linear Regression** | **0.8622** | **3.22** | **4.09** |
| Gradient Boosting | 0.8270 | 3.64 | 4.58 |
| Random Forest | 0.7710 | 4.28 | 5.27 |

## How to Run Locally

1. Clone the repository:
   ```bash
   git clone https://github.com/2502031030063-byte/student-performance-prediction.git
   cd student-performance-prediction
   ```
2. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the Streamlit application:
   ```bash
   streamlit run app.py
   ```
4. Open the local URL shown in your terminal (default: `http://localhost:8501`).
