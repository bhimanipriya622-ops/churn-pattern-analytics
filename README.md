# European Banking - Customer Segmentation & Churn Analytics (Streamlit)
1. `pip install -r requirements.txt`
2. `streamlit run app.py`   (if not recognised: `py -m pip install -r requirements.txt` then `py -m streamlit run app.py`)
Data: bank_segmented.csv (European_Bank.csv + derived segment fields; Surname removed).
High-value customer = Balance in the top 25% of all customers (>= 127,644).
Geographic Risk Index = country churn rate / overall churn rate of the filtered customers.
