Retail Customer Segmentation and Churn Prediction

Project Overview

This project focuses on analyzing retail customer behavior, identifying customer segments, predicting customer churn, and generating useful business insights using Python and Machine Learning.

Objectives

- Analyze retail customer purchasing behavior.
- Perform customer segmentation.
- Identify valuable customer groups.
- Predict customer churn.
- Generate business insights to support decision-making.

Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Machine Learning

Project Files

1. "first_analysis.py" – Initial data analysis.
2. "customer_segment_profiling.py" – Customer segmentation and profiling.
3. "churn_prediction.py" – Customer churn prediction.
4. "business_insights.py" – Business insights and recommendations.
5. "visualization.py" – Data visualization.

Project Workflow

1. Data collection and preprocessing.
2. Exploratory Data Analysis (EDA).
3. Customer segmentation.
4. Customer churn prediction.
5. Business insights and visualization.


 How to Run the Project

Follow these steps to run the Retail Customer Segmentation and Churn Prediction project on your local machine.
### 1. Clone the GitHub Repository
Open your terminal or VS Code terminal and execute:

```bash
git clone https://github.com/saisrivadlamudi19-afk/retail-customer-segmentation.git
```

Navigate to the project folder:

```bash
cd retail-customer-segmentation
```
### 2. Create a Virtual Environment
Create a Python virtual environment:

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment
For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

Then activate the environment again.

### 4. Install Required Libraries
Install all required Python packages using the requirements file:

```bash
pip install -r requirements.txt
```

### 5. Run the Python Scripts
Execute the Python scripts from the project root directory using:

```bash
python first_analysis.py
```

```bash
python business_insights.py
```

```bash
python customer_segment_profiling.py
```

```bash
python churn_prediction.py
```

```bash
python visualization.py
```

Additional segmentation analysis scripts are available inside the `retail-customer-segmentation` folder:

```bash
python retail-customer-segmentation/cluster_analysis.py
```

```bash
python retail-customer-segmentation/kmeans_segmentation.py
```

Run the relevant scripts individually according to the analysis you want to perform. Make sure the required input datasets are available in the expected `data` directories.

### 6. Open the Power BI Dashboard

1. Install Microsoft Power BI Desktop.
2. Open the `Retail_Sales_Dashboard.pbix` file.
3. Explore the three dashboard pages:
   - Retail Sales Dashboard
   - Customer Segmentation Analysis Dashboard
   - Customer Churn Prediction Dashboard

### 7. Explore the Results

The project generates customer segmentation analysis, business insights, churn prediction results, and visualizations to support data-driven business decisions.

Expected Outcomes

- Better understanding of customer behavior.
- Identification of different customer segments.
- Insights into customer churn.
- Data-driven business recommendations.

Conclusion

This project demonstrates how Python and Machine Learning can help retail businesses understand customers, improve retention strategies, and make better business decisions.
