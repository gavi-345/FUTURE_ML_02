# FUTURE_ML_02 - Support Ticket Classification

## Project Overview
This project is developed for the Future Interns Machine Learning Internship Task 2.  
The goal is to build a machine learning system that automatically classifies customer support tickets into categories and assigns priority levels such as High, Medium, and Low.

## Problem Statement
Customer support teams receive many tickets every day. Manually reading and assigning every ticket takes time.  
This project uses Natural Language Processing and Machine Learning to classify tickets faster and help support teams respond more efficiently.

## Features
- Text cleaning and preprocessing
- TF-IDF based feature extraction
- Ticket category classification
- Priority prediction
- Model evaluation using accuracy, classification report, and confusion matrix
- Saved trained models for future use

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Matplotlib
- TF-IDF Vectorizer
- Logistic Regression
- Joblib

## Dataset
A sample support ticket dataset is included in `support_tickets.csv`.  
The dataset contains:
- `ticket_text`
- `category`
- `priority`

## How to Run
1. Clone this repository:
```bash
git clone https://github.com/your-username/FUTURE_ML_02.git
cd FUTURE_ML_02
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the project:
```bash
python support_ticket_classification.py
```

## Output
The program generates:
- Category prediction results
- Priority prediction results
- Classification reports
- Confusion matrix images
- Saved ML models:
  - `category_model.pkl`
  - `priority_model.pkl`

## Sample Prediction
Example ticket:
> My account is locked and I need urgent access

Output:
- Category: Account Access
- Priority: High

## Internship Details
- Track: Machine Learning
- Task: Task 2
- Repository Name Format: `FUTURE_ML_02`

## Conclusion
This project helps support teams automatically classify customer issues and prioritize urgent tickets. It improves response speed, reduces manual effort, and supports better customer service decisions.