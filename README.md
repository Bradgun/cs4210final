# Phishing Email Detection Using Machine Learning

This repository uses machine learning to predict whether an email is legitimate or raises suspicions of phishing based on the contents of the email. The project uses TF-IDF to convert email text into numerical features for the models to read. The Logistic Regression model was chosen over the Naive Bayes model due to the testing results having a slight edge in terms of accurately predicting the legitimacy of the emails.

## Project Files

- main.py loads and cleans the dataset, trains both models, and compares their results.
- interface.py is where Streamlit application is implemented and users can input their texts. They can find out whether or not they should be suspicious of the text or not based on the prediction the model makes.
- email_model.pkl saves the Logistic Regression Model.
- vectorizer.pkl saves the TF-IDF vectorizer (saved so it doesn't have to rerun the entire thing again).

## Packages / Dependencies

- Python
- Pandas
- streamlit
- joblib
- scikit-learn

Install the required packages using the terminal:

    ```bash
    python3 -m pip install pandas streamlit joblib scikit-learn
    ```

## How to Run the Code

First, download the phishing emails dataset from Kaggle. You will have to login to have access to download the file as a ZIP.
https://www.kaggle.com/datasets/subhajournal/phishingemails

Once the file is downloaded, extract the ZIP file and place the CSV file in the same folder as main.py. Make sure that the CSV file name is Phishing_Email.csv.

Next, run main.py in the terminal to train the models and save the model files:

    ```bash
    python3 main.py
    ```

Next, run the Streamlit application:

    ```bash
    python3 -m streamlit run interface.py
    ```
    
Enter the text of an email in the textbox and click "Check Email" to get a prediction. To stop the application, press Control + C in the terminal.